"""A looping 360 video with its own sound from one panorama: LTX-2.3 (22B) animates the whole equirectangular picture.
Replaces Wan2.2 A14B + CubeComposer + RIFE + Foley: 24 fps from the start, picture and sound made together, no cube faces.
The clip is a ring, in width and in time. A panorama has no left or right edge and a loop has no first or last frame, but every
network here pads with zeros or stops at the border. So each one gets wrapped columns and wrapped latents around what it works on,
and the transformer sees the ring turned by a new random angle and cut open at a new random time at every noise level.
The panorama is one clean frame on that ring. (As first and last keyframe of a normal clip it freezes the whole scene.)
  text     the text encoder (Gemma 3) looks at the panorama and writes what moves, so the video gets nothing that is not in the picture
  stage 1  1920x960, 288 frames = 12 s, 8 steps; the steps that decide where things go see half of the clip twice
  stage 2  latent x2 upscale and 3 more steps at 3840x1920, in overlapping time windows
  env_flux3/bin/python scripts/pano_video_ltx.py [--only NAME,NAME] [--shard 0/2]
Input: jobs/pano_videos.json and the panorama of each scene (see pano_of); a job with a "prompt" uses that text instead of Gemma's.
Output: out/pano_video/NAME.mkv (lossless 3840x1920), NAME.wav, NAME.json. --model takes any LTX-2 folder in diffusers format."""
import argparse, json, subprocess, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
ROOT = Path('/workspace/code/pano_xr'); MC = ROOT / 'model-cache'
FPS, LATENTS, CELL, PAD = 24, 36, 32, 4             # a latent is 8 frames and 32 x 32 px; PAD: wrapped columns. At 30 fps the model repeats frames, like converted film
SOUND = 600 // FPS                                  # audio latents (25 per second) for 3 latents
SIGMAS = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]           # the noise levels the distilled model was trained for
SIGMAS2 = [0.909375, 0.725, 0.421875, 0.0]
LORAS = {'distilled': 'LTX-2.3/ltx-2.3-22b-distilled-lora-384-1.1.safetensors',         # 8 steps without guidance instead of 30 with it
         'static': 'LTX-2-19b-LoRA-Camera-Control-Static/ltx-2-19b-lora-camera-control-static.safetensors'}     # else the picture creeps and its two ends do not meet
Image.MAX_IMAGE_PIXELS = None
WRITER = """You write the prompt for an image-to-video model. The first picture is a 360 degree panorama of one place, the next four pictures are the same place seen to the left, ahead, to the right and behind. The model already sees the panorama, so the prompt only says what MOVES.
You get a wish list of motions that was written before the panorama existed. Things in it may be missing in the pictures.
Rules:
- For every wished motion look for the thing in the pictures. If you cannot see it clearly, leave it out completely. Never mention a missing thing, not even to say that it is missing.
- Add the natural small motion of other things that you can see and that move by themselves: water, leaves, grass, clouds, flames, smoke, cloth, animals.
- Ground, sand, rocks, moss, walls, buildings, furniture and trunks stand still. Do not mention them as moving.
- Every motion is gentle, goes on all the time and stays where it is. Nothing enters or leaves, nothing new appears, light and weather do not change.
- Say briefly where a thing is or what it looks like, so that it cannot be mistaken, but do not describe things that stand still.
- Present-progressive verbs, plain words, no feelings, no camera words, no sounds.
Answer with one paragraph of 40 to 90 words and nothing else."""


def wrap(x, p, dim=-1): n = x.shape[dim]; return x.index_select(dim, torch.arange(-p, n + p, device=x.device) % n)


class PerFrame:
    """A block's scale, shift or gate with one row per latent frame, because all tokens of a frame have the same noise level.
    diffusers writes the rows out for every token: 2 x 21 GB at 3840x1920."""
    def __init__(self, v): self.v = v                                                    # [batch, frames, channels]
    def split(self, x): return x.unflatten(1, (self.v.shape[1], -1)), self.v[:, :, None]
    def __rmul__(self, x): x, v = self.split(x); return (x * v).flatten(1, 2)
    def __radd__(self, x):
        if not torch.is_tensor(x): return PerFrame(x + self.v)                           # the 1 + scale of the blocks
        x, v = self.split(x); return (x + v).flatten(1, 2)


class Ring:
    """One noise step for a clip that is closed in width and in time."""
    def __init__(self, dit):
        self.dit, embed = dit, dit.time_embed.forward

        def time_embed(t, **kw):                                                         # t: every token of every frame
            rows, last = embed(t[::self.cells], **kw); return rows, last.repeat_interleave(self.cells, 0)
        dit.time_embed.forward = time_embed
        for b in dit.transformer_blocks:
            b.get_mod_params = lambda table, rows, n, b=b, f=b.get_mod_params: tuple(map(PerFrame, f(table, rows, n))) if table is b.scale_shift_table else f(table, rows, n)

    @torch.no_grad()
    def step(self, text, z, a, still, s, s2, rng, parts=1, W=2, span=(.25, .75), every=0):
        """Euler step from noise s to s2 for the picture z [1, 128, L, H, Wd] and the sound a [1, N, 128], in `parts` time windows
        that reach W latents over both ends and are blended there. The still is the last pixel frame of latent L - 1, or of every
        `every`-th latent in a clip that is longer than the model can look."""
        _, _, L, H, Wd = z.shape; N = a.shape[1]; d = z.device; n = L // parts; m = n + 2 * W; Wa = W * SOUND // 3; na = n * SOUND // 3; ma = na + 2 * Wa
        cut = 3 * int(rng.integers(round(span[0] * L / 3), round(span[1] * L / 3) + 1)); turn = int(rng.integers(Wd))
        ar = lambda *k: torch.arange(*k, device=d); cols = (ar(-PAD, Wd + PAD) + turn) % Wd; back = (ar(Wd) - turn) % Wd; w = Wd + 2 * PAD; T = m + 1; self.cells = H * w
        ramp = lambda n, W: torch.minimum((ar(n) + .5) / (2 * W), (n - ar(n) - .5) / (2 * W)).clamp(max=1); rv, ra = ramp(m, W)[None, None, :, None, None], ramp(ma, Wa)[None, :, None]
        vz, va = torch.zeros_like(z), torch.zeros_like(a); sg = torch.full((1,), s * 1000., device=d); b = torch.bfloat16; e = every or L
        side = lambda n: torch.stack([ar(n) * CELL, ar(1, n + 1) * CELL], -1).float()
        for i in range(parts):
            lats = (cut + i * n - W + ar(m)) % L; auds = ((cut + i * n) * SOUND // 3 - Wa + ar(ma)) % N
            k = (L - 1 - cut - i * n + W) % e; k += e * round((m / 2 - .5 - k) / e)        # window position of the still's latent, the one nearest to the middle; may be outside
            f0 = torch.cat([1. + 8 * ar(m), ar(1) + 8. + 8 * k]); shift = max(0., -float(f0.min())); f1 = f0 + torch.where(ar(T) < m, 8., 1.)
            c = torch.zeros(1, 3, T, H, w, 2, device=d); c[:, 0] = torch.stack([f0 + shift, f1 + shift], -1)[None, :, None, None] / FPS
            c[:, 1] = side(H)[None, None, :, None]; c[:, 2] = side(w)[None, None, None]
            mel = 4. * ar(ma) - 3; ac = (torch.stack([mel, mel + 4], -1) / 100 + W * 8 / FPS - Wa * .04 + shift / FPS).clamp(min=0)[None, None]
            x = torch.cat([z[:, :, lats], still], 2)[..., cols]; t = sg * (ar(T) < m)      # the still has no noise
            v, u = self.dit(hidden_states=x.flatten(2).transpose(1, 2).to(b), audio_hidden_states=a[:, auds].to(b), encoder_hidden_states=text[0], audio_encoder_hidden_states=text[1],
                            timestep=t.repeat_interleave(self.cells)[None], audio_timestep=sg, sigma=sg, audio_sigma=sg, encoder_attention_mask=text[2], audio_encoder_attention_mask=text[2],
                            num_frames=T, height=H, width=w, fps=float(FPS), audio_num_frames=ma, video_coords=c.flatten(2, 4), audio_coords=ac, isolate_modalities=False,
                            spatio_temporal_guidance_blocks=None, perturbation_mask=None, use_cross_timestep=True, attention_kwargs=None, return_dict=False)
            v = v.float().transpose(1, 2).unflatten(2, (T, H, w))[:, :, :m, :, PAD:-PAD][..., back]; vz.index_add_(2, lats, v * rv); va.index_add_(1, auds, u.float() * ra)
        return z + (s2 - s) * vz, a + (s2 - s) * va


class Pictures:
    """Panorama <-> latents, both ways with wrapped columns."""
    def __init__(self, vae): self.vae = vae; self.mean, self.std = (x.view(1, -1, 1, 1, 1).cuda().float() for x in (vae.latents_mean, vae.latents_std))
    def norm(self, z): return (z.float() - self.mean) / self.std
    def denorm(self, z): return z.float() * self.std + self.mean

    @torch.no_grad()
    def encode(self, im, w, h):
        x = torch.from_numpy(np.array(im.resize((w, h), Image.LANCZOS))).cuda().permute(2, 0, 1)[None, :, None].float() / 127.5 - 1
        return self.norm(self.vae.encode(wrap(x, 8 * CELL).to(self.vae.dtype)).latent_dist.mode()[..., 8:-8])

    @torch.no_grad()
    def decode(self, z, step=6, ctx=4, side=60):
        """The ring as uint8 frames, frame 0 is the still. Tiles of `side` columns and side / 2 rows with ctx latents around them: more context changes less than
        the rounding of bf16 does. (A window of more than 2^31 values inside the decoder makes the convolutions 50 times slower.)"""
        z = self.denorm(z).to(self.vae.dtype); L, H, W = z.shape[2:]; out = np.empty((8 * L, H * CELL, W * CELL, 3), np.uint8); ar = lambda a, b, n: torch.arange(a, b, device=z.device) % n
        for a in range(0, L, step):
            b = min(a + step, L); q = z.index_select(2, ar(a - ctx, b + ctx, L))
            for y in range(0, H, side // 2):
                for x in range(0, W, side):
                    y1, x1, top = min(y + side // 2, H), min(x + side, W), max(y - ctx, 0)
                    p = self.vae.decode(q[:, :, :, top:y1 + ctx].index_select(4, ar(x - ctx, x1 + ctx, W)), None, return_dict=False)[0][0, :, 8 * ctx - 7:8 * (ctx + b - a) - 7]
                    p = p[:, :, (y - top) * CELL:(y1 - top) * CELL, ctx * CELL:(ctx + x1 - x) * CELL]
                    out[8 * a:8 * b, y * CELL:y1 * CELL, x * CELL:x1 * CELL] = ((p.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).cpu().numpy()
        return np.roll(out, 1, 0)


def load_upsampler():
    from diffusers import LTX2LatentUpsamplerModel
    from safetensors.torch import load_file
    m = LTX2LatentUpsamplerModel(in_channels=128, mid_channels=1024, num_blocks_per_stage=4, dims=3, spatial_upsample=True, temporal_upsample=False,
                                 rational_spatial_scale=2.0, use_rational_resampler=False)
    m.load_state_dict(load_file(MC / 'LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors'))
    return m.to('cuda', torch.bfloat16).eval()


def views(im):
    """The panorama and four flat views (left, ahead, right, behind) for Gemma."""
    im = im.resize((3200, 1600), Image.LANCZOS); two = Image.new('RGB', (6400, 1600)); two.paste(im, (0, 0)); two.paste(im, (3200, 0))
    return [im.resize((896, 448), Image.LANCZOS)] + [two.crop((x, 300, x + 1000, 1300)).resize((896, 896), Image.LANCZOS) for x in (300, 1100, 1900, 2700)]


@torch.no_grad()
def write_motion(gemma, proc, im, wish):
    im = views(im)
    chat = [{'role': 'system', 'content': [{'type': 'text', 'text': WRITER}]}, {'role': 'user', 'content': [{'type': 'image'}] * len(im) + [{'type': 'text', 'text': f'Wished motions: {wish}.'}]}]
    x = proc(text=proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True), images=[im], return_tensors='pt').to(gemma.device, gemma.dtype)
    return ' '.join(proc.decode(gemma.generate(**x, max_new_tokens=300, do_sample=False)[0, x['input_ids'].shape[1]:], skip_special_tokens=True).split())


def full_prompt(motion, sound):                                                         # a "camera" or a "tripod" in the text gets painted into the scene
    return f'Style: realistic 360 degree equirectangular panorama video, the viewpoint stays completely still. {motion.rstrip(".")}. Sound: {sound}.'


@torch.no_grad()
def encode_text(pipe, prompt):
    e, m, _, _ = pipe.encode_prompt(prompt=prompt, negative_prompt=None, do_classifier_free_guidance=False, device='cuda', max_sequence_length=1024)
    return pipe.connectors(e, m, padding_side=pipe.tokenizer_padding_side)                 # for the picture, for the sound, mask


def pano_of(j):
    """The scene's 8K photo: a finished one from out/drive_photos (with joined ends if heal_seam.py was there), else the new panorama, upscaled or plain."""
    for d in ('pano_joined', 'drive_photos', 'pano8k', 'pano_iris'):
        if (f := ROOT / 'out' / d / f"{j['photo']}.png").exists(): return f


def ring_sound(pipe, a, pad=25):
    """The sound ring as a wave [samples, 2] at 48 kHz, sample 0 at frame 0. A second of wrapped latents on both sides feeds the decoders and is cut off."""
    x = pipe._denormalize_audio_latents(wrap(a, pad, 1), pipe.audio_vae.latents_mean, pipe.audio_vae.latents_std)
    mel = pipe.audio_vae.decode(pipe._unpack_audio_latents(x, x.shape[1], 16), return_dict=False)[0]          # 4 frames of 10 ms per latent
    return pipe.vocoder(mel)[0, :, 4 * pad * 480:4 * (pad + a.shape[1]) * 480].T.cpu().numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--jobs', default='jobs/pano_videos.json'); ap.add_argument('--out', default='out/pano_video')
    ap.add_argument('--only', default='', help='comma separated job names'); ap.add_argument('--shard', default='0/1', help='i/n: every n-th job from i')
    ap.add_argument('--model', default='model-cache/LTX-2.3-Diffusers'); ap.add_argument('--seed_add', type=int, default=0)
    a = ap.parse_args()
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True); i, n = map(int, a.shard.split('/')); only = set(filter(None, a.only.split(',')))
    jobs = [j for j in json.loads((ROOT / a.jobs).read_text()) if not only or j['name'] in only]
    if miss := only - {j['name'] for j in jobs}: raise SystemExit(f'not in {a.jobs}: {sorted(miss)}')
    jobs = [j for j in jobs[i::n] if not (out / (j['name'] + '.json')).exists()]
    if skip := [j['name'] for j in jobs if not pano_of(j)]: print('no panorama yet:', ' '.join(skip), flush=True)
    jobs = [j for j in jobs if pano_of(j)]
    if not jobs: return print('DONE nothing to do', flush=True)

    from diffusers import LTX2ConditionPipeline
    from transformers import AutoProcessor
    pipe = LTX2ConditionPipeline.from_pretrained(ROOT / a.model, torch_dtype=torch.bfloat16); proc = AutoProcessor.from_pretrained(ROOT / a.model / 'processor')
    for k, f in LORAS.items(): pipe.load_lora_weights((MC / f).parent, weight_name=Path(f).name, adapter_name=k)
    pipe.set_adapters(list(LORAS), [1.0] * len(LORAS)); pipe.fuse_lora(components=['transformer', 'connectors']); pipe.unload_lora_weights(); pipe.to('cuda')
    pipe.audio_vae.float(); pipe.vocoder.float()                                         # the vocoder is much worse in bf16
    ring, pic, up = Ring(pipe.transformer), Pictures(pipe.vae), load_upsampler()

    for j in jobs:
        seed = j['seed'] + a.seed_add; src = pano_of(j); im = Image.open(src).convert('RGB'); clock = [time.time()]; lap = lambda: (torch.cuda.synchronize(), clock.append(time.time()))
        rng = np.random.default_rng(seed); gen = torch.Generator('cuda').manual_seed(seed); noise = lambda *k: torch.randn(k, device='cuda', generator=gen)
        motion = j.get('prompt') or write_motion(pipe.text_encoder, proc, im, j['motion']); text = encode_text(pipe, full_prompt(motion, j['sound']))
        z, snd, still = noise(1, 128, LATENTS, 30, 60), noise(1, LATENTS * SOUND // 3, 128), pic.encode(im, 1920, 960)
        for s, s2 in zip(SIGMAS, SIGMAS[1:]): z, snd = ring.step(text, z, snd, still, s, s2, rng, W=9 if s > .9 else 2)    # with W=2 from the start the picture jumps at the cuts
        lap()
        with torch.no_grad(): z = pic.norm(up(wrap(wrap(pic.denorm(z), 8), 6, 2).to(up.dtype))[:, :, 6:-6, :, 16:-16])
        s = SIGMAS2[0]; z = z * (1 - s) + s * noise(*z.shape); x = snd * (1 - s) + s * noise(*snd.shape); still = pic.encode(im, 3840, 1920)
        for s, s2 in zip(SIGMAS2, SIGMAS2[1:]): z, x = ring.step(text, z, x, still, s, s2, rng, parts=4, span=(0, 1))    # x is dropped: stage 1 made the sound
        lap(); v = pic.decode(z); L, h, w = v.shape[:3]
        with torch.no_grad(): wav = ring_sound(pipe, snd)
        lap(); f = out / j['name']; subprocess.run(f'ffmpeg -y -v error -f f32le -ar 48000 -ac 2 -i - -c:a pcm_f32le {f}.wav'.split(), input=wav.astype(np.float32).tobytes(), check=True)
        subprocess.run(f'ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s {w}x{h} -r {FPS} -i - -c:v ffv1 -level 3 -g 1 -slices 16 -pix_fmt bgr0 {f}.mkv'.split(), input=v.data, check=True); lap()
        g = v[:, ::4, ::4].astype(np.float32); step = np.abs(np.roll(g, -1, 0) - g).mean((1, 2, 3))
        info = dict(name=j['name'], seed=seed, pano=str(src.relative_to(ROOT)), size=[w, h], frames=L, fps=FPS, sec=dict(zip(('stage1', 'stage2', 'decode', 'write'), np.diff(clock).round(1).tolist())),
                    vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1), step=round(float(step.mean()), 2), loop_step=round(float(step[-1]), 2), worst_step=[round(float(step.max()), 2), int(step.argmax())],
                    seam=round(float(np.abs(v[..., 0, :].astype(int) - v[..., -1, :]).mean()), 2), column_step=round(float(np.abs(np.diff(v[::8].astype(int), axis=2)).mean()), 2), motion=motion, sound=j['sound'])
        Path(f'{f}.json').write_text(json.dumps(info, indent=1, ensure_ascii=False)); print('VIDEO', json.dumps({k: x for k, x in info.items() if k not in ('motion', 'sound')}), flush=True)
    print('DONE', len(jobs), flush=True)


if __name__ == '__main__': main()

"""A looping 360 video with its own sound from one panorama: MiniMax-H3 (33B) animates the whole equirectangular picture.
Replaces Wan2.2 A14B + CubeComposer + RIFE + Foley: 24 fps from the start, picture and sound made together, no cube faces. Animals keep their shape.
The clip is a ring, in width and in time, like in pano_video_ltx.py: at every noise level the transformer sees it turned by a quarter or a half.
It also sees the first 5 frames once more behind the last ones, so the motion goes on over the loop point (with 22 frames the two views of them disagree and shards fly through the picture).
The text encoder looks at the panorama, too, so there is a text for each of the four angles (with only one the scene leaves the panorama after the first frames).
The panorama is the clean first and last picture of the window. Shorter windows with more looks at the panorama give frozen clips.
With some seeds H3 cuts to another scene in the middle. That shows after the first of the 8 steps, so such a seed is given up there; the finished clip is compared with the panorama once more.
  text     what moves comes from content/moves.py; without a text there H3's own text encoder (Qwen3-VL 32B) looks at the panorama and writes one. Then it reads the finished prompt
  video    8 steps with the Turbo LoRA; the 360 LoRA (rehan-fal) is left out, it paints blurred discs of light into the air
  env_flux3/bin/python scripts/pano_video_h3.py [--only NAME,NAME] [--shard 0/2]     several GPUs may work on the same list
Input: jobs/pano_videos.json and the panorama of each scene (see pano_of); a job with a "prompt" uses that text as it is instead of the written one.
Output: out/pano_h3/NAME.mkv (lossless), NAME.wav, NAME.json. License: MiniMax-H3 leaves out South Korea unless MiniMax agreed in writing."""
import argparse, json, os, re, subprocess, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
from safetensors.torch import load_file
from pano_video_ltx import WRITER as CALM, pano_of, views
from take_job import take
ROOT = Path('/workspace/code/pano_xr'); MC = ROOT / 'model-cache'
FPS, CHUNK, LAT, TAIL, PAD = 24, 17, 5, 2, 8        # 5 latents are 17 frames; TAIL: latents seen again behind the end; PAD: wrapped latent columns (16 px) for the VAE
TICK = 5 / 3                                        # a video frame on H3's clock, which counts audio latents (40 per second)
STEPS, TURNS = 8, (0, 2, 1, 3)                      # TURNS: quarters of a turn, one step after the other
SEEDS, CLIPS = 6, 3                                 # seeds to try, whole clips to make for a scene
LEAST = (.5, .75), (.3, .6)                         # likeness after the first step, worst and mean of all latents: the clip has not left the scene; and for a scene without such a seed. Higher values pick the clips that hardly move
TURBO = 'Minimax-h3-Turbo/minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors'
STYLE = ('eqr360 360-degree equirectangular panorama video: the whole sphere around the viewer unwrapped into one frame, straight ahead in the centre, '
         'directly behind at the left and right edges which join seamlessly, the horizon running straight across the middle. The viewpoint stays completely still, one continuous shot. ')
WRITER = CALM.replace('- Every motion is gentle, goes on all the time', '- Begin with the largest motion, the one that fills the widest part of the view: the sky, clouds, water, a field in the wind, mist, big animals or machines.\n'
                      '- Every motion is slow and calm but wide and easy to see, never slight, faint or subtle. It goes on all the time')           # H3 does what it reads: "slightly" and "faintly" gave clips that looked like photos
CLEAR = 'The view is perfectly clear and empty of floating specks, and everything is in crisp focus from near to far.'
Image.MAX_IMAGE_PIXELS = None


def wrap(x, p, q=None, dim=-1): n = x.shape[dim]; return x.index_select(dim, torch.arange(-p, n + (p if q is None else q), device=x.device) % n)


def load(names, dtype=torch.bfloat16):
    from diffusers import ModularPipeline
    p = ModularPipeline.from_pretrained(str(MC / 'MiniMax-H3'))
    for c in p._component_specs.values():                                                # the index names the hub, the files are here
        if getattr(c, 'pretrained_model_name_or_path', None): c.pretrained_model_name_or_path = str(MC / 'MiniMax-H3')
    p.load_components(names, dtype=dtype); return p


@torch.no_grad()
def add_lora(dit, f, strength=1.):
    """Adds a LoRA to the weights: names of diffusers (Turbo) or of the original code, where q, k and v are one layer (360)."""
    sd, mods = load_file(MC / f), dict(dit.named_modules()); done = 0

    def put(n, A, B, k): nonlocal done; w = mods[n].weight; w.copy_((w.float() + k * (B.float().cuda() @ A.float().cuda())).to(w.dtype)); done += 1
    for a in [k for k in sd if '.lora_A' in k]:
        A, B, n = sd[a], sd[a.replace('lora_A', 'lora_B')], a.split('.lora_A')[0]; k = strength * float(sd.get(n + '.alpha', A.shape[0])) / A.shape[0]
        n = n.replace('diffusion_model.token_refiner.blocks', 'token_refiner.refiner_blocks').replace('diffusion_model.blocks', 'transformer_blocks').replace('out_proj', 'to_out.0')
        if n.endswith('qkv_proj'): [put(n.replace('qkv_proj', q), A, b, k) for q, b in zip(('to_q', 'to_k', 'to_v'), B.chunk(3))]
        else: put(n, A, B, k)
    print('LORA', f, done, flush=True)


def clear(text, sep):
    """Without the clauses about things that the model cannot draw: small things in the air or in the water become large blurred spots in front of the viewer,
    and small animals on the way (a bird is about 10 pixels long) change into blobs and strokes. They keep the small movements that the model gives them by itself."""
    bad = r'particle|dust|mote|spray|drople|bubble|speck|plankton|^no |^(?!.*(water|pool|stream|sunlight)).*sparkl'; small = r'(?<!jelly)fish|bird|gull|butterfl|insect|\bbees?\b|\bbats?\b|dragonfl|pterosaur|drone|flock|swallow|eagle|hawk'
    way = r'fly|flies|flap|glid|dart|swim|swoop|circl|drift|hover|danc|soar|cross|wheel|float|turn'; f = lambda r, s: re.search(r, s, re.I)
    text = re.sub(r' *\b(gently|slightly|subtly|faintly|softly|barely|a little|a bit)\b|\b(gentle|slight|subtle|faint|tiny), ', '', text)      # these words stop the movement
    return sep.join(s for s in text.split(sep) if not f(bad, s) and not f(r'remains? |no other motion|stands? still|hangs? still', s) and not (f(small, s) and f(way, s))) or text


@torch.no_grad()
def write_motion(p, im, wish):
    wish = clear(wish, ', '); im = views(im); chat = [{'role': 'system', 'content': [{'type': 'text', 'text': WRITER}]}, {'role': 'user', 'content': [{'type': 'image', 'image': x} for x in im] + [{'type': 'text', 'text': f'Wished motions: {wish}.'}]}]
    x = p.processor.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt').to('cuda')
    return clear(' '.join(p.processor.decode(p.text_encoder.generate(**x, max_new_tokens=300, do_sample=False)[0, x['input_ids'].shape[1]:], skip_special_tokens=True).split()), '. ')


def like(x, y):
    """How much every picture of x looks like y in its large shapes: 1 the same, 0 nothing in common. [n, rows, columns, channels]"""
    f = lambda v: (lambda p: (p - p.mean((2, 3), keepdim=True)).flatten(1))(torch.nn.functional.avg_pool2d(v.permute(0, 3, 1, 2).float(), 4)); return torch.nn.functional.cosine_similarity(f(x), f(y))


def moved(v, P=16):
    """How much the clip is a film and not a photo: 1 - correlation of the pattern of small and of large parts with the same place half a second later; blind to light and tone (.02: a photo with a shimmer, .05 and more: things move everywhere)."""
    F = torch.nn.functional; g = torch.from_numpy(v[::12]).cuda().float().mean(3)[:, None]; sum_ = 0.; m = lambda x: F.avg_pool2d(x, P, P // 2)
    for k in v.shape[1] // 384, v.shape[1] // 96:
        x = F.avg_pool2d(g, k); mu = m(x); var = (m(x * x) - mu ** 2).clamp(0) + 3; r = (1 - (m(x[1:] * x[:-1]) - mu[1:] * mu[:-1] + 3) / (var[1:] * var[:-1]).sqrt())[1:-1].median(0).values[0]
        w = torch.cos((torch.arange(len(r), device=r.device) + .5 - len(r) / 2) / len(r) * np.pi); sum_ += ((r.mean(1) * w).sum() / w.sum()).item()
    return sum_


def glide(v, B=24, R=14, every=17):
    """How far the clip carries the viewer along (0: stands still, about .1: a step of 15 cm and back, felt in the headset). The movement above flat ground that best explains where the parts of the lower half
    of the first picture are later: block matches on 768x384, a line fit that gives little weight to what moves by itself (waves, animals)."""
    F = torch.nn.functional; g = F.avg_pool2d(torch.from_numpy(v[::every]).cuda().float().mean(3)[:, None], v.shape[1] // 384)[:, 0]; H, W = g.shape[1:]; g = wrap(g, B + R); most = 0.
    y, x = (k.flatten() for k in torch.meshgrid(torch.arange(H * 11 // 20, H - B - R - B, B // 2), torch.arange(0, W, B // 2), indexing='ij')); near = lambda f, r: torch.stack([f[i - r:i + B + r, j + B + R - r:j + 2 * B + R + r] for i, j in zip(y.tolist(), x.tolist())])
    a = near(g[0], 0); a = a - a.mean((1, 2), keepdim=True); one = torch.ones(1, 1, B, B, device='cuda'); e, p = (((y + B / 2) / H - .5) * np.pi).cuda(), ((x + B / 2) / W * 2 * np.pi).cuda(); n = 2 * R + 1
    for f in g[1:]:
        s = near(f, R); m, q = F.conv2d(s[:, None], one)[:, 0], F.conv2d(s[:, None] ** 2, one)[:, 0]; c, k = (F.conv2d(s[None], a[:, None], groups=len(a))[0] / ((q - m ** 2 / B ** 2).clamp(1) * (a ** 2).sum((1, 2))[:, None, None].clamp(1)).sqrt()).flatten(1).max(1)
        u = (a.std((1, 2)) > 6) & (c > .6)                                               # parts with a pattern that are found again
        if u.sum() < 60: continue
        E, P, d = e[u], p[u], torch.stack([(k % n - R)[u] * 2 * np.pi / W * torch.cos(e[u]), (k // n - R)[u] * np.pi / H]); w = torch.ones_like(E); t = torch.sin(E); o = torch.zeros_like(E)
        A = torch.cat([torch.stack([-t * torch.sin(P), -t * torch.cos(P), torch.cos(E)], 1), torch.stack([-t ** 2 * torch.cos(P), t ** 2 * torch.sin(P), o], 1)])      # forward, sideways, turn
        for _ in range(8): r = w.repeat(2).sqrt()[:, None]; z = torch.linalg.lstsq(A * r, d.flatten()[:, None] * r).solution[:, 0]; l = (d.flatten() - A @ z).view(2, -1).norm(dim=0); w = 1 / (1 + (l / .02) ** 2)
        most = max(most, (z[:2].norm() * (1 - (w * l ** 2).sum() / (w * d.norm(dim=0) ** 2).sum().clamp(1e-6)).clamp(0)).item())
    return most


def flicker(v):
    """How much the picture jumps from frame to frame without going anywhere: surf that is new in every frame, reflections that blink. The 9th strongest bend of the brightness at the worst spot of 11 degrees; calm water has 5 to 25.
    The spots are equally large everywhere on the sphere: a leaf straight overhead is stretched over the whole width of the picture and would count as a flash."""
    F = torch.nn.functional; g = torch.cat([F.avg_pool2d(torch.from_numpy(v[k:k + 32]).cuda().float().mean(-1)[:, None], v.shape[1] // 192) for k in range(10, len(v) - 3, 32)])[:len(v) - 13]; g = F.avg_pool2d(g, 3, 1, 1)
    d = F.avg_pool2d((g[2:] - 2 * g[1:-1] + g[:-2]).abs(), (12, 1), (6, 1))[:, 0]; n = d.shape[1]; wide = [min(int(12 / np.cos(((r + 1) / (n + 1) - .5) * np.pi)), d.shape[2]) for r in range(n)]
    return max(F.avg_pool1d(torch.cat([d[:, r:r + 1], d[:, r:r + 1, :w]], 2), w, 6).sort(0, descending=True).values[8].max().item() for r, w in enumerate(wide))


def steady(v, s=8):
    """Without jumps of the light: H3 darkens a whole hillside for a few frames now and then. The light of every patch of 22 degrees follows its own mean over about a second; what moves, and light that changes slowly, stays. Dark patches (fireworks, lanterns) are left alone."""
    F = torch.nn.functional; H, W = v.shape[1:3]; k = torch.exp(-.5 * (torch.arange(-3 * s, 3 * s + 1.) / s) ** 2); k = (k / k.sum()).tolist(); out = np.empty_like(v)
    g = torch.cat([F.avg_pool2d(torch.from_numpy(v[i:i + 16].copy()).cuda().float().mean(3)[:, None], 32) for i in range(0, len(v), 16)]); g = F.avg_pool2d(F.pad(wrap(g, 2), (0, 0, 1, 1), mode='replicate'), 3, 1)
    l = torch.log(g + 8); d = (sum(q * torch.roll(l, i - 3 * s, 0) for i, q in enumerate(k)) - l).clamp(-.35, .35) * ((g.median(0, keepdim=True).values - 20) / 30).clamp(0, 1); c = 32
    for i in range(0, len(v), 16):
        q = F.interpolate(d[i:i + 16], scale_factor=c, mode='bicubic', align_corners=False)[..., c:-c].exp().permute(0, 2, 3, 1); out[i:i + 16] = (torch.from_numpy(v[i:i + 16].copy()).cuda().float() * q + 8 * (q - 1)).clamp(0, 255).round().byte().cpu().numpy()
    return out


def stays(v, im):
    """Does the clip stay in the scene of the panorama?  Worst frame: likeness (whole picture or lower half, because a sky may change), shift of the colour (the light may change); the change over the loop point, also as a multiple of a usual step; whether the viewer glides; how much moves; and how much flickers."""
    s = lambda x: torch.nn.functional.avg_pool2d(x.float().permute(0, 3, 1, 2), 6).permute(0, 2, 3, 1); x = torch.cat([s(torch.from_numpy(v[k:k + 32]).cuda()) for k in range(0, len(v), 32)]); y = s(torch.from_numpy(np.array(im))[None].cuda()); h = x.shape[1] // 2
    m, c = y.mean((1, 2)), x.mean((1, 2)); c = c - (c * m).sum(1, keepdim=True) / (m * m).sum() * m; g = (x[-1] - x[0]).mean(-1); like_ = max(like(x, y).min().item(), like(x[:, h:], y[:, h:]).min().item()); hue = c.abs().max().item(); far = moved(v); loop = (g - g.mean()).abs().mean().item(); go = glide(v); flick = flicker(v)
    s = v[:, ::8, ::8].astype(np.float32); s = np.abs(np.roll(s, -1, 0) - s).mean((1, 2, 3)); join = float(s[-1] / s.mean())
    return dict(like=round(like_, 2), hue=round(hue, 1), loop=round(loop, 1), join=round(join, 2), glide=round(go, 3), moved=round(far, 3), flick=round(flick, 1), ok=like_ > .85 and hue < 25 and loop < 12 and join < 2.2 and go < .01 and far > .03 and flick < 35)


def full_prompt(motion, sound, extra=CLEAR): return f'{STYLE}{motion.rstrip(".")}. {extra} overall_soundscape: {sound}. No music, no speech.'


@torch.no_grad()
def encode_text(p, prompt, im):
    """The prompt with the panorama in front of it twice, as first and as last picture; for the four angles."""
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3FL2VATextEncoderStep
    b = MiniMaxH3FL2VATextEncoderStep().init_pipeline(); b.update_components(text_encoder=p.text_encoder, tokenizer=p.tokenizer, processor=p.processor)
    s = [b(prompt=prompt, keyframes=[Image.fromarray(np.roll(im, k * im.width // 4, 1))] * 2) for k in range(4)]; return dict(e=[x.get('prompt_embeds').cpu() for x in s], tags=s[0].get('text_token_tags').cpu())


class Pictures:
    """The video VAE with wrapped columns, and with wrapped latents around the loop point."""
    def __init__(self, p):
        self.vae, c = p.vae, lambda x: torch.tensor(x, device='cuda').view(1, -1, 1, 1, 1)
        self.m, self.s, self.pm, self.ps = c(p.vae.config.latents_mean), c(p.vae.config.latents_std), c(p.pixel_mean), c(p.pixel_std)

    @torch.no_grad()
    def encode(self, im):
        x = torch.from_numpy(np.array(im)).cuda().permute(2, 0, 1)[None, :, None].float().div(255)
        z = self.vae.encode(wrap((x - self.pm) / self.ps, 16 * PAD), return_dict=False)[0].sample(generator=torch.Generator().manual_seed(42))
        return ((z.half().float().cuda() - self.m) / self.s)[..., PAD:-PAD]

    @torch.no_grad()
    def decode(self, z):
        """[1, 24, latents, h, w] -> uint8 frames [n, H, W, 3]. The VAE works on groups of 17 frames and blends 5 frames into the next group: one group before, 5 frames after."""
        n = z.shape[2] // LAT * CHUNK; x = self.vae.decode(wrap(wrap(z, LAT, TAIL, 2), PAD) * self.s + self.m, return_dict=False)[0]
        x = x[:, :, CHUNK:CHUNK + n, :, 16 * PAD:-16 * PAD]
        return torch.cat([((v.float() * self.ps + self.pm).clamp(0, 1) * 255).round().byte().cpu() for v in x.split(17, 2)], 2)[0].permute(1, 2, 3, 0).contiguous().numpy()


@torch.no_grad()
def decode_sound(p, a, pad=40):
    """The sound ring [2, latents, 32] as a wave [samples, 2] at 48 kHz. A second of wrapped latents on both sides is cut off."""
    c = p.audio_vae.config; f = lambda v: torch.tensor(v, device='cuda').view(1, -1, 1); k = p.audio_sampling_rate // 40
    x = p.audio_vae.decode(wrap(a, pad, dim=1).transpose(1, 2) * f(c.latents_std) + f(c.latents_mean), return_dict=False)[0].float().reshape(2, -1)[:, k * pad:k * (pad + a.shape[1])]
    n = x.shape[1] * 48000 // p.audio_sampling_rate; return (torch.fft.irfft(torch.fft.rfft(x), n) * n / x.shape[1]).T.contiguous().cpu().numpy()       # resampled as a ring, too


class Ring:
    """The noise steps of a clip that is closed in width and in time. z: [latents, rows, columns, 96], a: [2, latents, 32]"""
    def __init__(self, p): self.p = p

    @torch.no_grad()
    def run(self, text, still, n, gen, least=None):
        """n: length of the loop in groups of 17 frames, a multiple of 3 (51 frames are 85 audio latents). Picture, sound, likeness after the first step; without picture and sound if that is less than `least`."""
        from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep as Lay, MiniMaxH3SetTimestepsStep as Times, patchify_video_latents as patch
        p, dit = self.p, self.p.transformer; h, w = still.shape[-2:]; L, A = LAT * n, round(CHUNK * n * TICK); tags = text['tags']; e = [x.cuda() for x in text['e']]; T = len(tags); cells = h * w // 4
        noise = lambda *k: torch.randn(k, device='cuda', generator=gen); keep = p.keyframe_noise_aug; clean = patch(still, p.patch_size).view(1, h // 2, w // 2, -1)
        still = patch(still * keep + noise(*still.shape) * (1 - keep), p.patch_size).view(1, h // 2, w // 2, -1)
        z, a = noise(L, h // 2, w // 2, still.shape[-1]), noise(2, A, 32); W = L + TAIL; AW = round((CHUNK * n + 5) * TICK)
        S, SA = ([s * b / (1 + (s - 1) * b) for b in np.linspace(1, 0, STEPS + 1).tolist()] for s in (12, 3))                     # H3's noise levels: picture, sound
        pos, tag, vi, ai, ti, nc, _ = Lay.build_packed_sequence(tags, W, h, w, AW, p.patch_size, 2, p.audio_tag, p.video_tag, ('first',) * 2)
        pos[T:T + cells, 0] = T; pos[T + cells:T + 2 * cells, 0] = T + CHUNK * n * TICK                                          # the panorama at both ends
        pos, tag, vi, ai, ti = (x.cuda() for x in (pos, tag, vi, ai, ti)); iv, ia = torch.arange(W, device='cuda') % L, torch.arange(AW, device='cuda') % A
        for i in range(STEPS):
            q = TURNS[i % 4]; r = q * w // 8; t, ix = (x.cuda() for x in Times.build_row_timesteps(vi.cpu(), ai.cpu(), nc, 0, T, 1 - S[i], 1 - SA[i], max(1 - S[i], keep), 1.))
            d, da, m, ma = torch.zeros_like(z), torch.zeros_like(a), torch.zeros(L, 1, 1, 1, device='cuda'), torch.zeros(1, A, 1, device='cuda')
            x = torch.cat([still, still, z[iv]]).roll(r, 2)
            v, va = dit(hidden_states=x.reshape(1, -1, x.shape[-1]), audio_hidden_states=a[:, ia].reshape(1, -1, 32), encoder_hidden_states=e[q], timestep=t, timestep_indices=ix, token_tags=tag,
                        position_ids=pos, video_indices=vi, audio_indices=ai, text_indices=ti, return_dict=False)
            d.index_add_(0, iv, v[0, nc:].float().view(W, *z.shape[1:]).roll(-r, 2)); m.index_add_(0, iv, torch.ones(W, 1, 1, 1, device='cuda'))
            da.index_add_(1, ia, va[0].float().view(2, AW, 32)); ma.index_add_(1, ia, torch.ones(1, AW, 1, device='cuda'))
            if i == 0:                                                                                                       # z + S d is the clip as the model sees it now
                x = z + S[i] * d / m; low = x.shape[1] // 2; c = torch.maximum(like(x, clean), like(x[:, low:], clean[:, low:])); first = [round(c.min().item(), 2), round(c.mean().item(), 2)]
                if least and (first[0] < least[0] or first[1] < least[1]): return None, None, first
            z = z + (S[i] - S[i + 1]) * d / m; a = a + (SA[i] - SA[i + 1]) * da / ma
        return z.view(L, h // 2, w // 2, 24, 2, 2).permute(3, 0, 1, 4, 2, 5).reshape(1, 24, L, h, w), a, first


def make(ring, pic, text, im, groups, seed, tries=None):
    """The first seed whose clip stays in the scene, else the best of what was made: frames, sound latents, notes."""
    still, first, clips = pic.encode(im), {}, []

    def clip(s, least=None):
        z, snd, first[s] = ring.run(text, still, groups, torch.Generator('cuda').manual_seed(s), least)
        if z is not None: v = steady(pic.decode(z)); clips.append((v, snd, dict(seed=s, **stays(v, im)))); print('CLIP', first[s], clips[-1][2], flush=True)
        if z is not None and tries and not clips[-1][2]['ok']: subprocess.run(f'ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s {v.shape[2]}x{v.shape[1]} -r {FPS} -i - -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p {tries}_{s}.mp4'.split(), input=v.data, check=True)   # to see why it was refused
    for least in LEAST:
        for s in sorted((seed + 1000 * k for k in range(SEEDS)), key=lambda s: -sum(first.get(s, (0, 0)))):
            if s in first and (any(c[2]['seed'] == s for c in clips) or first[s][0] < least[0] or first[s][1] < least[1]): continue
            if len(clips) < CLIPS and not (clips and clips[-1][2]['ok']): clip(s, least)
    if not clips: clip(max(first, key=lambda s: sum(first[s])))
    v, snd, note = max(clips, key=lambda c: (c[2]['ok'], c[2]['like'] - c[2]['loop'] / 40 - 5 * c[2]['glide'] + min(4 * c[2]['moved'], .2) - max(c[2]['flick'] - 25, 0) / 50)); return v, snd, dict(**note, first=first)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--jobs', default='jobs/pano_videos.json'); ap.add_argument('--out', default='out/pano_h3')
    ap.add_argument('--only', default='', help='comma separated job names'); ap.add_argument('--shard', default='0/1', help='i/n: every n-th job from i first, then the rest')
    ap.add_argument('--size', default='1536x768'); ap.add_argument('--groups', type=int, default=18, help='length in groups of 17 frames, a multiple of 3 and at least 12 (12 = 8.5 s, 18 = 12.75 s)')
    ap.add_argument('--seed_add', type=int, default=0)
    a = ap.parse_args()
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True); i, n = map(int, a.shard.split('/')); only = set(filter(None, a.only.split(','))); w, h = map(int, a.size.split('x'))
    jobs = [j for j in json.loads((ROOT / a.jobs).read_text()) if not only or j['name'] in only]
    if miss := only - {j['name'] for j in jobs}: raise SystemExit(f'not in {a.jobs}: {sorted(miss)}')
    jobs = [j for k in range(n) for j in jobs[(i + k) % n::n] if not (out / (j['name'] + '.json')).exists()]
    if skip := [j['name'] for j in jobs if not pano_of(j)]: print('no panorama yet:', ' '.join(skip), flush=True)
    jobs = [j for j in jobs if pano_of(j)]
    if not jobs: return print('DONE nothing to do', flush=True)
    open_pano = lambda j: Image.open(pano_of(j)).convert('RGB').resize((w, h), Image.LANCZOS); text_of = lambda j: out / f"{j['name']}.{w}.text.pt"

    want = lambda j: j.get('prompt') or j.get('moves'); fresh = lambda j: text_of(j).exists() and want(j) in (None, torch.load(text_of(j), mmap=True)['motion'])
    if new := [j for j in jobs if not (out / f"{j['name']}.json").exists() and not fresh(j)]:   # encoder and transformer do not fit on the GPU together
        p = load(['text_encoder', 'tokenizer', 'processor']); p.text_encoder.cuda()
        for j in new:
            if fresh(j): continue
            motion = want(j) or write_motion(p, Image.open(pano_of(j)).convert('RGB'), j['motion'])
            torch.save(dict(**encode_text(p, full_prompt(motion, j['sound'], '' if 'prompt' in j else CLEAR), open_pano(j)), motion=motion), t := text_of(j).with_suffix(f'.{os.getpid()}')); t.replace(text_of(j)); print('TEXT', j['name'], motion, flush=True)
        del p; torch.cuda.empty_cache()

    tries = out / 'tries'; tries.mkdir(exist_ok=True)
    p = load(['transformer', 'vae', 'audio_vae']); [getattr(p, k).cuda().eval() for k in ('transformer', 'vae', 'audio_vae')]
    add_lora(p.transformer, TURBO)
    ring, pic = Ring(p), Pictures(p)
    for j in jobs:
        if not take(out, j['name']): continue
        clock = [time.time()]; lap = lambda: (torch.cuda.synchronize(), clock.append(time.time())); text = torch.load(text_of(j)); torch.cuda.reset_peak_memory_stats()
        v, snd, note = make(ring, pic, text, open_pano(j), a.groups, j['seed'] + a.seed_add, tries / j['name']); lap(); wav = decode_sound(p, snd); lap(); f = out / j['name']; L = len(v)
        subprocess.run(f'ffmpeg -y -v error -f f32le -ar 48000 -ac 2 -i - -c:a pcm_f32le {f}.wav'.split(), input=wav.astype(np.float32).tobytes(), check=True)
        subprocess.run(f'ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s {w}x{h} -r {FPS} -i - -c:v ffv1 -level 3 -g 1 -slices 16 -pix_fmt bgr0 {f}.mkv'.split(), input=v.data, check=True); lap()
        g = v[:, ::2, ::2].astype(np.float32); step = np.abs(np.roll(g, -1, 0) - g).mean((1, 2, 3)); lum = v[:, ::8, ::8].astype(float).mean((1, 2, 3))
        info = dict(name=j['name'], **note, pano=str(pano_of(j).relative_to(ROOT)), size=[w, h], frames=L, fps=FPS, sec=dict(zip(('picture', 'sound', 'write'), np.diff(clock).round(1).tolist())),
                    sound_sec=round(len(wav) / 48000, 3), vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1), step=round(float(step.mean()), 2), loop_step=round(float(step[-1]), 2), worst_step=[round(float(step.max()), 2), int(step.argmax())],
                    seam=round(float(np.abs(v[..., 0, :].astype(int) - v[..., -1, :]).mean()), 2), column_step=round(float(np.abs(np.diff(v[::8].astype(int), axis=2)).mean()), 2), light=[round(float(x)) for x in lum[::17]], motion=text['motion'], sound=j['sound'])
        Path(f'{f}.json').write_text(json.dumps(info, indent=1, ensure_ascii=False)); print('VIDEO', json.dumps({k: x for k, x in info.items() if k not in ('motion', 'sound')}), flush=True)
    print('DONE', len(jobs), flush=True)


if __name__ == '__main__': main()

"""Takes small things out of a 360 picture before a video is made from it: animals with a broken body, which H3 would melt even more, or a trunk that ends in the air.
  env_flux3/bin/python scripts/pano_erase.py [--only capybara_pond_p1] [--steps 40]
jobs/erase.json: {name: {src, spots: [[yaw, pitch, width, height], ...] in degrees, fill: what is there instead, seed}}. FLUX.2 klein base 9B + the outpaint LoRA of heal_seam.py fills the spots of one place (1024 columns at 4096x2048) from what is around them.
Writes the picture back to `src`; the one before stays as out/before_erase/<name>.png and is read again when the job is repeated."""
import argparse, json, time
import cv2, numpy as np, torch
from PIL import Image, ImageDraw, ImageFilter
from heal_seam import C, H, MC, PROMPT, ROOT, W


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--only', default=''); ap.add_argument('--steps', type=int, default=40); ap.add_argument('--guidance', type=float, default=4.0); a = ap.parse_args()
    jobs = json.loads((ROOT / 'jobs/erase.json').read_text()); only = set(filter(None, a.only.split(','))); keep = ROOT / 'out/before_erase'; keep.mkdir(parents=True, exist_ok=True)
    from diffusers import Flux2KleinInpaintPipeline
    pipe = Flux2KleinInpaintPipeline.from_pretrained(MC / 'FLUX.2-klein-base-9B', torch_dtype=torch.bfloat16)
    pipe.load_lora_weights(str(MC / 'flux-2-klein-9B-360-erp-outpaint-lora'), weight_name='flux-2-klein-9B-360-erp-outpaint-lora_V1.safetensors'); pipe.to('cuda'); pipe.set_progress_bar_config(disable=True)
    for name, j in jobs.items():
        if only and name not in only or not only and (keep / f'{name}.png').exists(): continue
        t = time.time(); f = ROOT / j['src']; big = ROOT / 'out/pano8k' / f.name; f = big if big.exists() else f; k = keep / f'{name}.png'
        if not k.exists(): k.write_bytes(f.read_bytes())
        im = Image.open(k).convert('RGB'); size = im.size; yaw = j['spots'][0][0]; turn = int(round(yaw / 360 * W)); full = np.roll(np.asarray(im.resize((W, H), Image.LANCZOS)), -turn, 1); x0 = (W - C) // 2; old = full[:, x0:x0 + C]
        m = Image.new('L', (C, H)); d = ImageDraw.Draw(m)
        for y, p, w, h in j['spots']:
            cx, cy = C / 2 + ((y - yaw + 180) % 360 - 180) / 360 * W, (90 - p) / 180 * H; rx, ry = w / 720 * W, h / 360 * H; d.rounded_rectangle((cx - rx, cy - ry, cx + rx, cy + ry), min(rx, ry) * .6, fill=255)
        hole = np.asarray(m.filter(ImageFilter.MaxFilter(49))) > 0; seen = old.copy(); seen[hole] = (0, 255, 0)                          # the model must not see what is to go; 24 px wider than what is pasted, the green leaves a line along the border
        new = pipe(prompt=PROMPT + ' ' + j['fill'], image=Image.fromarray(seen), mask_image=Image.fromarray((hole * 255).astype(np.uint8)), width=C, height=H, strength=1.0, num_inference_steps=a.steps, guidance_scale=a.guidance, generator=torch.Generator('cuda').manual_seed(j.get('seed', 1))).images[0]
        new = np.asarray(new.resize((C, H), Image.BICUBIC)); r = np.asarray(m); bx = cv2.boundingRect(r); r = r.copy(); r[[0, -1]] = 0; r[:, [0, -1]] = 0
        new = cv2.seamlessClone(new.copy(), old.copy(), r, (bx[0] + bx[2] // 2, bx[1] + bx[3] // 2), cv2.NORMAL_CLONE)                                       # the fill of plain water or sky is a little lighter than what is around it: take over its detail, not its level
        soft = np.asarray(m.filter(ImageFilter.GaussianBlur(5))).astype(np.float32)[..., None] / 255
        full = full.copy(); full[:, x0:x0 + C] = (old * (1 - soft) + new * soft + .5).clip(0, 255).astype(np.uint8); done = Image.fromarray(np.roll(full, turn, 1)).resize(size, Image.LANCZOS)
        g = np.zeros((H, W), np.float32); g[:, x0:x0 + C] = np.asarray(m.filter(ImageFilter.MaxFilter(25))).astype(np.float32) / 255; g = np.asarray(Image.fromarray(np.roll(g, turn, 1)).resize(size, Image.BILINEAR))[..., None]      # outside the spots the picture keeps its own pixels
        Image.fromarray((np.asarray(im) * (1 - g) + np.asarray(done) * g + .5).clip(0, 255).astype(np.uint8)).save(f, compress_level=1); print('ERASE', name, round(time.time() - t, 1), flush=True)
    print('DONE', flush=True)


if __name__ == '__main__': main()

"""Content-matched fakes: pass each REAL image through a diffusion-model autoencoder.
Same patient, anatomy, markers and brightness; only the generator's decoder fingerprint differs."""
import argparse
from pathlib import Path
import numpy as np, torch
from PIL import Image
from diffusers import AutoencoderKL, AutoencoderTiny
from tqdm import tqdm

VAES = {  # name: (class, Hugging Face repo) - all openly downloadable
    "sdvae":   (AutoencoderKL,   "stabilityai/sd-vae-ft-mse"),
    "sdxlvae": (AutoencoderKL,   "madebyollin/sdxl-vae-fp16-fix"),
    "taesd":   (AutoencoderTiny, "madebyollin/taesd"),
}
DATA = Path("data/processed")

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", choices=VAES, required=True)
    ap.add_argument("--bs", type=int, default=4)
    args = ap.parse_args()

    cls, repo = VAES[args.vae]
    vae = cls.from_pretrained(repo, torch_dtype=torch.float16).to("cuda").eval()
    out = DATA / f"recon_{args.vae}"; out.mkdir(exist_ok=True)
    files = sorted((DATA / "real").glob("*.png"))

    for i in tqdm(range(0, len(files), args.bs), desc=args.vae):
        batch = files[i:i + args.bs]
        x = np.stack([np.asarray(Image.open(f).convert("L"), np.float32) / 127.5 - 1 for f in batch])
        x = torch.from_numpy(x)[:, None].repeat(1, 3, 1, 1).half().cuda()      # grey -> 3ch, [-1, 1]
        if isinstance(vae, AutoencoderTiny):
            y = vae.decode(vae.encode(x).latents).sample
        else:
            y = vae.decode(vae.encode(x).latent_dist.mean).sample
        y = ((y.float().clamp(-1, 1).mean(1) + 1) * 127.5).round().byte().cpu().numpy()
        for f, img in zip(batch, y):
            Image.fromarray(img, mode="L").save(out / f.name)                   # same filename as the real image

    print(f"Saved {len(files)} reconstructions to {out}")

if __name__ == "__main__":
    main()

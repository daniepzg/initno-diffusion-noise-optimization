
from diffusers import StableDiffusionPipeline
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch
import csv
import os

device = "cuda" if torch.cuda.is_available() else "cpu"
output_dir = "opt_steps"
os.makedirs(output_dir, exist_ok=True)

prompts = [
    "a cat playing soccer",
    "a futuristic cityscape at sunset",
    "a dog riding a skateboard",
    "a painting of a robot in Van Gogh style"
]

seeds = [42, 123, 999, 2024, 7]

pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5").to(device)
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

def compute_clip_score(image: Image.Image, prompt: str):
    inputs = clip_processor(text=[prompt], images=image, return_tensors="pt", padding=True).to(device)
    outputs = clip_model(**inputs)
    logits_per_image = outputs.logits_per_image
    return logits_per_image.item()

results = []

for prompt in prompts:
    for seed in seeds:
        torch.manual_seed(seed)
        initial_latents = torch.randn((1, 4, 64, 64), device=device, dtype=torch.float32)

        image_before = pipe(prompt, latents=initial_latents).images[0]
        score_before = compute_clip_score(image_before, prompt)
        image_before_path = os.path.join(output_dir, f"{prompt[:30].replace(' ', '_')}_seed{seed}_before.png")
        image_before.save(image_before_path)

        latents = initial_latents.clone().detach().requires_grad_(True)
        optimizer = torch.optim.Adam([latents], lr=0.05)

        for i in range(20):
            optimizer.zero_grad()
            image = pipe(prompt, latents=latents, num_inference_steps=25).images[0]
            score = compute_clip_score(image, prompt)
            loss = -torch.tensor(score, requires_grad=True, device=device)
            loss.backward()
            optimizer.step()
        
        image_after = pipe(prompt, latents=latents).images[0]
        score_after = compute_clip_score(image_after, prompt)
        image_after_path = os.path.join(output_dir, f"{prompt[:30].replace(' ', '_')}_seed{seed}_after.png")
        image_after.save(image_after_path)

        results.append([prompt, seed, score_before, score_after])
        print(f"Prompt: '{prompt}', Seed: {seed}, Before: {score_before:.4f}, After: {score_after:.4f}")

# Save results to CSV
csv_path = os.path.join(output_dir, "clip_scores.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Prompt", "Seed", "CLIP_Before", "CLIP_After"])
    writer.writerows(results)

print(f"✅ Results saved to {csv_path}")


import argparse
import pickle
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image


# ============================================================
# 1. CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 128
NUM_CLASSES = 10

# 1.0 = full latent-condition difference
# 0.0 = no severity modification
STYLE_STRENGTH = 0.5

INVERSION_STEPS = 800
INVERSION_LR = 0.01
LPIPS_WEIGHT = 0.5

OUTPUT_DIR = Path("inference/final_output")


# ============================================================
# 2. MODEL PATHS
# ============================================================

MODEL_PATHS = {

    "potato": {

        "early blight":
        "style_gan/Potato/potato_early_blight_sgan.pkl",

        "late blight":
        "style_gan/Potato/potato_late_blight_sgan.pkl",

        "mosaic":
        "style_gan/Potato/potato_mosaic_sgan.pkl",
    },

    "cotton": {

        "bacterial blight":
        "style_gan/Cotton/cotton_bacterial_blight_sgan.pkl",

        "curl virus":
        "style_gan/Cotton/cotton_curl_virus_sgan.pkl",

        "fussarium wilt":
        "style_gan/Cotton/cotton_fussarium_wilt_sgan.pkl",
    },

    "tea": {

        "helopeltis":
        "style_gan/Tea/tea_helopeltis_sgan.pkl",

        "red rust":
        "style_gan/Tea/tea_red_rust_sgan.pkl",

        "red spider":
        "style_gan/Tea/tea_red_spider_sgan.pkl",

        "sunlight scorching":
        "style_gan/Tea/tea_sunlight_scorching_sgan.pkl",

        "thrips":
        "style_gan/Tea/tea_thrips_sgan.pkl"
    }
}


# ============================================================
# 3. LPIPS MODEL
# ============================================================

lpips_fn = lpips.LPIPS(net="vgg").to(DEVICE)
lpips_fn.eval()

for param in lpips_fn.parameters():
    param.requires_grad_(False)


# ============================================================
# 4. LOAD INPUT IMAGE
# ============================================================

def load_image(image_path):
    """
    Load an image and convert it to a tensor.

    Output:
        Shape: [1, 3, 128, 128]
        Range: [-1, 1]
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Input image not found: {image_path}"
        )

    image = Image.open(image_path).convert("RGB")

    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.LANCZOS
    )

    image_np = np.asarray(image).astype(np.float32) / 255.0

    image_tensor = torch.from_numpy(image_np)
    image_tensor = image_tensor.permute(2, 0, 1)

    # Normalize [0, 1] to [-1, 1]
    image_tensor = image_tensor * 2.0 - 1.0

    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor.to(DEVICE)


# ============================================================
# 5. LOAD STYLEGAN2 MODEL
# ============================================================

def load_model(plant, disease):
    """
    Load the corresponding StyleGAN2-ADA checkpoint.
    """

    plant = plant.strip().lower()
    disease = disease.strip().lower()

    model_key = (plant, disease)

    if model_key not in MODEL_PATHS:
        raise ValueError(
            f"No model registered for {plant} - {disease}.\n"
            f"Available models: {list(MODEL_PATHS.keys())}"
        )

    model_path = Path(MODEL_PATHS[model_key])

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}\n"
            "Update its path in MODEL_PATHS."
        )

    print(f"Loading model: {model_path}")

    # Only load pickle files from trusted sources.
    with open(model_path, "rb") as f:
        checkpoint = pickle.load(f)

    if "G_ema" not in checkpoint:
        raise KeyError(
            "The checkpoint does not contain G_ema."
        )

    G = checkpoint["G_ema"].eval().to(DEVICE)

    # Verify conditional model configuration.
    if G.c_dim != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} conditional classes, "
            f"but the model has c_dim={G.c_dim}."
        )

    # Freeze model parameters. Gradients can still flow
    # through the generator to the optimized latent vector.
    G.requires_grad_(False)

    print("Model loaded successfully.")
    print(f"Device: {DEVICE}")
    print(f"Conditional classes: {G.c_dim}")

    return G


# ============================================================
# 6. SEVERITY CONDITION
# ============================================================

def severity_to_condition(severity_percent):
    """
    Convert severity percentage into a one-hot condition.

    Mapping:
        10%  -> class 0
        20%  -> class 1
        ...
        100% -> class 9

    This implementation accepts only the ten severity
    categories used during training.
    """

    severity_percent = int(severity_percent)

    if severity_percent not in range(10, 101, 10):
        raise ValueError(
            "Severity must be one of: "
            "10, 20, 30, ..., 100."
        )

    class_index = (severity_percent // 10) - 1

    condition = torch.zeros(
        1,
        NUM_CLASSES,
        device=DEVICE
    )

    condition[0, class_index] = 1.0

    return condition


# ============================================================
# 7. IMAGE INVERSION
# ============================================================

def invert_image(
    img_tensor,
    G,
    c_source,
    steps=INVERSION_STEPS,
    lr=INVERSION_LR,
    lpips_weight=LPIPS_WEIGHT
):
    """
    Optimize a StyleGAN latent vector to reconstruct
    the input image.

    Returns:
        w_opt: optimized latent representation
        z_init: original random latent vector
    """

    print("Starting image inversion...")

    # Generate one random latent vector.
    z_init = torch.randn(
        1,
        G.z_dim,
        device=DEVICE
    )

    # Initialize W+ using the source severity condition.
    with torch.no_grad():
        w_init = G.mapping(z_init, c_source)

    # Optimize the latent representation.
    w_opt = w_init.detach().clone()
    w_opt.requires_grad_(True)

    optimizer = torch.optim.Adam(
        [w_opt],
        lr=lr
    )

    for step in range(steps):

        optimizer.zero_grad()

        # Generate reconstruction using fixed noise.
        reconstructed = G.synthesis(
            w_opt,
            noise_mode="const"
        )

        # Pixel reconstruction loss.
        loss_l2 = torch.mean(
            (reconstructed - img_tensor) ** 2
        )

        # Perceptual reconstruction loss.
        loss_lpips = lpips_fn(
            reconstructed,
            img_tensor
        ).mean()

        # Combined objective.
        loss = loss_l2 + lpips_weight * loss_lpips

        loss.backward()
        optimizer.step()

        if step % 100 == 0:
            print(
                f"Inversion step: {step}/{steps} | "
                f"Total loss: {loss.item():.6f} | "
                f"L2: {loss_l2.item():.6f} | "
                f"LPIPS: {loss_lpips.item():.6f}"
            )

    print("Image inversion completed.")

    return w_opt.detach(), z_init


# ============================================================
# 8. APPLY TARGET SEVERITY
# ============================================================

def apply_severity(
    img_path,
    source_severity,
    target_severity,
    G
):
    """
    Modify the input image towards the target severity.

    The source and target conditions use the same random
    latent vector to calculate the conditional latent
    difference.
    """

    # Load input image.
    img_tensor = load_image(img_path)

    # Obtain source and target conditions.
    c_source = severity_to_condition(source_severity)
    c_target = severity_to_condition(target_severity)

    print(f"Source severity: {source_severity}%")
    print(f"Target severity: {target_severity}%")

    # --------------------------------------------------------
    # Step 1: Invert the original image.
    # --------------------------------------------------------

    w_real, z_init = invert_image(
        img_tensor,
        G,
        c_source
    )

    # --------------------------------------------------------
    # Step 2: Calculate the latent representations for
    # the same random latent under both conditions.
    # --------------------------------------------------------

    with torch.no_grad():

        w_source = G.mapping(
            z_init,
            c_source
        )

        w_target = G.mapping(
            z_init,
            c_target
        )

        # ----------------------------------------------------
        # Step 3: Apply the conditional latent difference
        # to the inverted input image.
        # ----------------------------------------------------

        latent_difference = w_target - w_source

        w_final = (
            w_real
            + STYLE_STRENGTH * latent_difference
        )

        # ----------------------------------------------------
        # Step 4: Generate the modified image.
        # ----------------------------------------------------

        img_out = G.synthesis(
            w_final,
            noise_mode="const"
        )

    # Convert output from [-1, 1] to [0, 1].
    img_out = (img_out.clamp(-1, 1) + 1.0) / 2.0

    # Convert tensor to PIL image.
    img_np = (
        img_out[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy() * 255.0
    ).round().astype(np.uint8)

    output_image = Image.fromarray(img_np)

    print("Severity modification completed.")

    return output_image


# ============================================================
# 9. COMPLETE INFERENCE PIPELINE
# ============================================================

def gen_style_gan(
    plant,
    disease,
    image_path,
    source_severity,
    target_severity
):
    """
    Complete inference pipeline:
        1. Load model.
        2. Load input image.
        3. Invert input image.
        4. Apply target severity.
        5. Save output image.
    """

    G = load_model(plant, disease)

    output_image = apply_severity(
        image_path=image_path,
        source_severity=source_severity,
        target_severity=target_severity,
        G=G
    )

    # Create output directory.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Create a unique output filename.
    input_name = Path(image_path).stem

    output_name = (
        f"{input_name}_{plant}_{disease.replace(' ', '_')}"
        f"_{source_severity}to{target_severity}.png"
    )

    output_path = OUTPUT_DIR / output_name

    output_image.save(output_path)

    print("\nInference completed successfully.")
    print(f"Output saved at: {output_path}")

    return output_path


# ============================================================
# 10. COMMAND LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Conditional StyleGAN2 severity transfer"
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the input leaf image"
    )

    parser.add_argument(
        "--plant",
        type=str,
        required=True,
        help="Plant name, e.g. potato, cotton, tea"
    )

    parser.add_argument(
        "--disease",
        type=str,
        required=True,
        help="Disease name"
    )

    parser.add_argument(
        "--source",
        type=int,
        required=True,
        help="Original image severity: 10, 20, ..., 100"
    )

    parser.add_argument(
        "--target",
        type=int,
        required=True,
        help="Desired severity: 10, 20, ..., 100"
    )

    args = parser.parse_args()

    gen_style_gan(
        plant=args.plant,
        disease=args.disease,
        image_path=args.image,
        source_severity=args.source,
        target_severity=args.target
    )

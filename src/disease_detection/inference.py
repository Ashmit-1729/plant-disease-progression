def format_disease_name(name):

    # remove _train if present
    name = name.replace("_Train", "").replace("_train", "")

    # tokenize by underscore
    tokens = name.split("_")

    # capitalize words
    tokens = [t.capitalize() for t in tokens]

    # join with space
    return " ".join(tokens)


def predict_disease_from_name(image_path, plant_name):

    import torch
    import torch.nn as nn
    import torchvision.transforms as T
    import torchvision.models as models
    from PIL import Image


    # -----------------------------
    # CONFIG
    # -----------------------------
    DISEASE_MODEL_PATHS = {
        "Cotton": r"./plants/cotton/checkpoints/cotton.pth",
        "Potato": r"./plants/potato/checkpoints/potato.pth",
        "Tea": r"./plants/tea/checkpoints/tea.pth",
    }

    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -----------------------------
    # VALIDATE PLANT NAME
    # -----------------------------
    if plant_name not in DISEASE_MODEL_PATHS:
        raise ValueError(f"No disease model available for plant: {plant_name}")

    # -----------------------------
    # TRANSFORM
    # -----------------------------
    transform = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])

    # -----------------------------
    # MODEL BUILDER
    # -----------------------------
    def build_mobilenet(num_classes):

        model = models.mobilenet_v2(pretrained=False)

        in_features = model.classifier[1].in_features

        model.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_features, num_classes)
        )

        return model

    # -----------------------------
    # CHECKPOINT LOADER
    # -----------------------------
    def load_checkpoint(path):

        ckpt = torch.load(path, map_location=DEVICE)

        if "model_state_dict" in ckpt:
            state = ckpt["model_state_dict"]
        else:
            state = ckpt

        if "class_to_idx" in ckpt:
            class_to_idx = ckpt["class_to_idx"]
        else:
            raise Exception("class_to_idx missing in checkpoint")

        num_classes = len(class_to_idx)

        model = build_mobilenet(num_classes)
        model.load_state_dict(state)
        model.to(DEVICE)
        model.eval()

        idx_to_class = {v: k for k, v in class_to_idx.items()}

        return model, idx_to_class

    # -----------------------------
    # IMAGE LOADER
    # -----------------------------
    img = Image.open(image_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(DEVICE)

    # -----------------------------
    # LOAD DISEASE MODEL
    # -----------------------------
    disease_ckpt = DISEASE_MODEL_PATHS[plant_name]

    disease_model, disease_idx_to_class = load_checkpoint(disease_ckpt)

    # -----------------------------
    # DISEASE PREDICTION
    # -----------------------------
    with torch.no_grad():

        logits = disease_model(x)
        probs = torch.softmax(logits, dim=1)

        disease_prob, disease_idx = torch.max(probs, dim=1)

        raw_disease = disease_idx_to_class[disease_idx.item()]
        disease_name = format_disease_name(raw_disease)
        disease_conf = disease_prob.item()

    # -----------------------------
    # RETURN RESULTS
    # -----------------------------
    return {
        "plant": plant_name,
        "plant_confidence": 1.0,
        "disease": disease_name,
        "disease_confidence": float(disease_conf)
    }
import logging
import hydra
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from omegaconf import DictConfig, OmegaConf
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

from lib.model import TinyLidarNet, TinyLidarNetSmall, TinyLidarImageNet
from lib.data import MultiSeqConcatDataset
from lib.loss import WeightedSmoothL1Loss

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def clean_numerical_tensor(x: torch.Tensor) -> torch.Tensor:
    """Safely remove NaN and inf values."""
    if torch.isnan(x).any() or torch.isinf(x).any():
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x


def debug_data_statistics(train_loader, val_loader):
    """Print data statistics to help diagnose issues."""
    logger.info("=" * 50)
    logger.info("DATA STATISTICS DEBUG")
    logger.info("=" * 50)
    
    train_batch = next(iter(train_loader))
    val_batch = next(iter(val_loader))
    
    if len(train_batch) == 3:
        scan, rgb, target = train_batch
        logger.info(f"Train - Scan shape: {scan.shape}, RGB shape: {rgb.shape}, Target shape: {target.shape}")
        logger.info(f"Train - Scan range: [{scan.min():.4f}, {scan.max():.4f}]")
        logger.info(f"Train - RGB range: [{rgb.min():.4f}, {rgb.max():.4f}]")
        logger.info(f"Train - RGB non-zero ratio: {(rgb > 0).float().mean():.4f}")
        logger.info(f"Train - Target (accel, steer) range: [{target.min():.4f}, {target.max():.4f}]")
        logger.info(f"Train - Target mean: {target.mean(dim=0)}")
        logger.info(f"Train - Target std: {target.std(dim=0)}")
        
        val_scan, val_rgb, val_target = val_batch
        logger.info(f"Val - Target mean: {val_target.mean(dim=0)}")
        logger.info(f"Val - Target std: {val_target.std(dim=0)}")
    else:
        scan, target = train_batch
        logger.info(f"Scan shape: {scan.shape}, Target shape: {target.shape}")
        logger.info(f"Target mean: {target.mean(dim=0)}, std: {target.std(dim=0)}")
    
    logger.info("=" * 50)


def debug_model_output(model, batch, device):
    """Check if model outputs are reasonable."""
    model.eval()
    with torch.no_grad():
        if len(batch) == 3:
            scan, rgb, target = batch
            scan = scan.to(device).unsqueeze(1)
            rgb = rgb.to(device)
            output = model(scan, rgb)
        else:
            scan, target = batch
            scan = scan.to(device).unsqueeze(1)
            output = model(scan)
        
        logger.info("=" * 50)
        logger.info("MODEL OUTPUT DEBUG")
        logger.info("=" * 50)
        logger.info(f"Output shape: {output.shape}")
        logger.info(f"Output range: [{output.min():.4f}, {output.max():.4f}]")
        logger.info(f"Output mean: {output.mean(dim=0)}")
        logger.info(f"Output std: {output.std(dim=0)}")
        logger.info(f"Target mean: {target.mean(dim=0)}")
        
        if output.std() < 1e-6:
            logger.error("CRITICAL: Model output is nearly constant!")
        
        logger.info("=" * 50)
    model.train()


@hydra.main(config_path="./config", config_name="train", version_base="1.2")
def main(cfg: DictConfig):
    print("------ Configuration ------")
    print(OmegaConf.to_yaml(cfg))
    print("---------------------------")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # === Determine Mode ===
    model_name = cfg.model.name
    use_method_a = model_name == "TinyLidarImageNet"

    print(f"[INFO] Model: {model_name}")
    print(f"[INFO] Method A (Projection): {use_method_a}")
    print(f"[INFO] Method B (Full Image): {use_method_b}")

    # === Dataset Loading ===
    train_dir = Path(cfg.data.train_dir)
    val_dir = Path(cfg.data.val_dir)
    
    # Check if train and val are the same directory
    use_split = cfg.data.get("use_split", False) or (train_dir == val_dir)
    split_ratio = cfg.data.get("split_ratio", 0.8)
    
    if use_split or train_dir == val_dir:
        logger.info(f"Using {split_ratio*100:.0f}% / {(1-split_ratio)*100:.0f}% train/val split from {train_dir}")
        
        full_dataset = MultiSeqConcatDataset(
            train_dir,
            max_range=30.0,
            project_images=use_method_a,
            load_images=use_method_b
        )
        
        # Split dataset
        total_size = len(full_dataset)
        train_size = int(total_size * split_ratio)
        val_size = total_size - train_size
        
        # Use random_split with a fixed seed for reproducibility
        generator = torch.Generator().manual_seed(42)
        train_dataset, val_dataset = random_split(
            full_dataset, 
            [train_size, val_size],
            generator=generator
        )
        
        logger.info(f"Split: Train={len(train_dataset)}, Val={len(val_dataset)}")
    else:
        train_dataset = MultiSeqConcatDataset(
            train_dir,
            max_range=30.0,
            project_images=use_method_a,
            load_images=use_method_b
        )
        val_dataset = MultiSeqConcatDataset(
            val_dir,
            max_range=30.0,
            project_images=use_method_a,
            load_images=use_method_b
        )

    train_loader = DataLoader(
        train_dataset, 
        batch_size=cfg.train.batch_size, 
        shuffle=True, 
        num_workers=cfg.train.num_workers,
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=cfg.train.batch_size, 
        shuffle=False, 
        num_workers=cfg.train.num_workers,
        pin_memory=True
    )

    # === Debug Data ===
    # debug_data_statistics(train_loader, val_loader)

    # === Model ===
    if model_name == "TinyLidarNet":
        model = TinyLidarNet(
            input_dim=cfg.model.input_dim,
            output_dim=cfg.model.output_dim
        )
    elif model_name == "TinyLidarNetSmall":
        model = TinyLidarNetSmall(
            input_dim=cfg.model.input_dim,
            output_dim=cfg.model.output_dim
        )
    elif model_name == "TinyLidarImageNet":
        model = TinyLidarImageNet(
            input_dim=cfg.model.input_dim,
            output_dim=cfg.model.output_dim,
            img_channels=cfg.model.get("img_channels", 3)
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model = model.to(device)

    # === Debug Model Output ===
    # first_batch = next(iter(train_loader))
    # debug_model_output(model, first_batch, device)

    # === Loss, Optimizer ===
    criterion = WeightedSmoothL1Loss(
        accel_weight=cfg.train.loss.accel_weight,
        steer_weight=cfg.train.loss.steer_weight
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    # === Pretrained ===
    if cfg.train.pretrained_path:
        ckpt = torch.load(cfg.train.pretrained_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        logger.info(f"Loaded pretrained weights from {cfg.train.pretrained_path}")

    # === Setup Logging ===
    save_dir = Path(cfg.train.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(cfg.train.log_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    writer = SummaryWriter(log_dir=str(log_dir))

    best_val_loss = float('inf')
    patience_counter = 0

    # === Training Loop ===
    for epoch in range(cfg.train.epochs):
        model.train()
        train_loss = 0.0
        
        for batch in tqdm(train_loader, desc=f"[Train] Epoch {epoch+1}/{cfg.train.epochs}"):
            optimizer.zero_grad()
            
            if use_method_a:
                scan, rgb, target = batch
                scan = scan.to(device).unsqueeze(1)
                rgb = rgb.to(device)
                target = target.to(device)
                
                scan = clean_numerical_tensor(scan)
                rgb = clean_numerical_tensor(rgb)
                
                outputs = model(scan, rgb)
            elif use_method_b:
                scan, img, target = batch
                scan = scan.to(device).unsqueeze(1)
                img = img.to(device)
                target = target.to(device)
                outputs = model(scan, img)
            else:
                scan, target = batch
                scan = scan.to(device).unsqueeze(1)
                target = target.to(device)
                outputs = model(scan)
            
            outputs = clean_numerical_tensor(outputs)
            loss = criterion(outputs, target)
            
            if torch.isnan(loss) or torch.isinf(loss):
                logger.warning(f"NaN/Inf loss detected, skipping batch")
                continue
                
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        # === Validation ===
        val_loss = validate(model, val_loader, device, criterion, use_method_a, use_method_b)
        
        scheduler.step(val_loss)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1:03d}: Train={train_loss:.4f} | Val={val_loss:.4f} | LR={current_lr:.6f}")
        
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("LR", current_lr, epoch)

        # === Save Best Model ===
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            save_path = save_dir / "best_model.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, save_path)
            print(f"[SAVE] Best model updated: {save_path} (val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= cfg.train.early_stop_patience:
                print(f"[STOP] Early stopping triggered after {epoch+1} epochs")
                break

    writer.close()
    print("Training complete.")


def validate(model, loader, device, criterion, use_method_a: bool, use_method_b: bool):
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        for batch in loader:
            if use_method_a:
                scan, rgb, target = batch
                scan = scan.to(device).unsqueeze(1)
                rgb = rgb.to(device)
                target = target.to(device)
                outputs = model(scan, rgb)
            elif use_method_b:
                scan, img, target = batch
                scan = scan.to(device).unsqueeze(1)
                img = img.to(device)
                target = target.to(device)
                outputs = model(scan, img)
            else:
                scan, target = batch
                scan = scan.to(device).unsqueeze(1)
                target = target.to(device)
                outputs = model(scan)
            
            loss = criterion(outputs, target)
            total_loss += loss.item()
            
    return total_loss / len(loader)


if __name__ == "__main__":
    main()

"""
GoogLeNet Training Script with Checkpoint Support
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from base_trainer import BaseTrainer

def create_googlenet(num_classes=2, pretrained=True):
    """Create GoogLeNet model for binary classification"""
    if pretrained:
        model = models.googlenet(weights=models.GoogLeNet_Weights.DEFAULT, aux_logits=True, init_weights=False)
    else:
        model = models.googlenet(weights=None, aux_logits=True, init_weights=False)
    
    model.fc = nn.Linear(1024, num_classes)

    # Modify auxiliary classifiers if they exist
    if hasattr(model, 'aux1'):
        model.aux1.fc2 = nn.Linear(1024, num_classes)
    if hasattr(model, 'aux2'):
        model.aux2.fc2 = nn.Linear(1024, num_classes)

    return model

def get_data_loaders(data_dir, batch_size=32, num_workers=4):
    """Create data loaders with appropriate transforms"""
    
    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    train_dataset = ImageFolder(f'{data_dir}/train', transform=train_transform)
    val_dataset = ImageFolder(f'{data_dir}/val', transform=val_transform)
    
    use_pin_memory = torch.cuda.is_available()
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                            shuffle=True, num_workers=num_workers, pin_memory=use_pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                          shuffle=False, num_workers=num_workers, pin_memory=use_pin_memory)
    
    return train_loader, val_loader

def train_googlenet(resume=False, use_tuning=True):
    """Train GoogLeNet with hyperparameter tuning"""
    
    BATCH_SIZE = 32
    OPTIMIZER = 'adam'
    PATIENCE = 6
    
    LEARNING_RATES = [0.001, 0.0001, 0.00001]
    TUNING_EPOCHS = 10
    FINAL_EPOCHS = 30
    
    print("Creating GoogLeNet model...")
    model = create_googlenet(num_classes=2, pretrained=True)
    
    trainer = BaseTrainer(
        model_name='googlenet',
        model=model,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        checkpoint_dir='checkpoints'
    )
    
    print("Loading data...")
    train_loader, val_loader = get_data_loaders(
        data_dir='dataset_split',
        batch_size=BATCH_SIZE
    )
    
    if use_tuning:
        trainer.train_with_tuning(
            train_loader=train_loader,
            val_loader=val_loader,
            learning_rates=LEARNING_RATES,
            tuning_epochs=TUNING_EPOCHS,
            final_epochs=FINAL_EPOCHS,
            optimizer_type=OPTIMIZER,
            tuning_patience=3,
            final_patience=PATIENCE,
            resume=resume
        )
    else:
        trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=FINAL_EPOCHS,
            learning_rate=LEARNING_RATES[0],
            optimizer_type=OPTIMIZER,
            patience=PATIENCE,
            resume=resume
        )
    
    print("\nTraining complete! Checkpoints saved in checkpoints/googlenet/")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train GoogLeNet for skin cancer classification')
    parser.add_argument('--resume', action='store_true', help='Resume training from checkpoint')
    parser.add_argument('--no-tuning', action='store_true', help='Skip hyperparameter tuning')
    args = parser.parse_args()
    
    train_googlenet(resume=args.resume, use_tuning=not args.no_tuning)

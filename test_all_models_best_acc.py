"""
Test All Models Using Best Accuracy Checkpoint (best_acc.pth)
Generates confusion matrix and ROC curve for each model
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, roc_curve, auc, f1_score
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid tkinter issues
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
import json
import time

# Model creation functions
def create_alexnet(num_classes=2):
    model = models.alexnet(weights=None)
    model.classifier[6] = nn.Linear(4096, num_classes)
    return model

def create_vgg16(num_classes=2):
    model = models.vgg16(weights=None)
    model.classifier[6] = nn.Linear(4096, num_classes)
    return model

def create_vgg19(num_classes=2):
    model = models.vgg19(weights=None)
    model.classifier[6] = nn.Linear(4096, num_classes)
    return model

def create_resnet18(num_classes=2):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(512, num_classes)
    return model

def create_resnet50(num_classes=2):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(2048, num_classes)
    return model

def create_resnet101(num_classes=2):
    model = models.resnet101(weights=None)
    model.fc = nn.Linear(2048, num_classes)
    return model

def create_googlenet(num_classes=2):
    model = models.googlenet(weights=None, aux_logits=False, init_weights=False)
    model.fc = nn.Linear(1024, num_classes)
    return model

def create_densenet169(num_classes=2):
    model = models.densenet169(weights=None)
    model.classifier = nn.Linear(1664, num_classes)
    return model

def create_mobilenetv2(num_classes=2):
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(1280, num_classes)
    return model

def create_mobilenetv3_small(num_classes=2):
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(1024, num_classes)
    return model

def create_mobilenetv3_large(num_classes=2):
    model = models.mobilenet_v3_large(weights=None)
    model.classifier[3] = nn.Linear(1280, num_classes)
    return model

# Model registry
MODEL_REGISTRY = {
    'alexnet': create_alexnet,
    'vgg16': create_vgg16,
    'vgg19': create_vgg19,
    'resnet18': create_resnet18,
    'resnet50': create_resnet50,
    'resnet101': create_resnet101,
    'googlenet': create_googlenet,
    'densenet169': create_densenet169,
    'mobilenetv2': create_mobilenetv2,
    'mobilenetv3_small': create_mobilenetv3_small,
    'mobilenetv3_large': create_mobilenetv3_large,
}

def get_test_loader(data_dir='dataset_split', batch_size=32):
    """Create test data loader"""
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    test_dataset = ImageFolder(f'{data_dir}/test', transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, 
                            num_workers=4, pin_memory=torch.cuda.is_available())
    
    return test_loader, test_dataset.classes

def load_checkpoint(checkpoint_path, device='cpu'):
    """Load checkpoint file"""
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        return checkpoint
    except Exception as e:
        print(f"Error loading checkpoint {checkpoint_path}: {e}")
        return None

def test_single_model(model_name, checkpoint_type='best_acc', device='cuda'):
    """
    Test a single model using specified checkpoint
    
    Args:
        model_name: Name of the model (e.g., 'alexnet', 'vgg16')
        checkpoint_type: Type of checkpoint ('best_acc', 'best_loss', 'best_recall', 'best')
        device: Device to run on
    """
    print(f"\n{'='*70}")
    print(f"🔬 TESTING MODEL: {model_name.upper()}")
    print(f"📦 Checkpoint: {checkpoint_type}.pth")
    print(f"{'='*70}\n")
    
    # Setup paths
    checkpoint_dir = Path('checkpoints') / model_name
    checkpoint_path = checkpoint_dir / f'checkpoint_{checkpoint_type}.pth'
    plots_dir = checkpoint_dir / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if checkpoint exists
    if not checkpoint_path.exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return None
    
    # Load checkpoint
    checkpoint = load_checkpoint(checkpoint_path, device)
    if checkpoint is None:
        return None
    
    # Create model
    if model_name not in MODEL_REGISTRY:
        print(f"❌ Unknown model: {model_name}")
        return None
    
    model = MODEL_REGISTRY[model_name](num_classes=2)
    model = model.to(device)
    
    # Load model state
    if 'best_model_state' in checkpoint and checkpoint_type == 'best_acc':
        model.load_state_dict(checkpoint['best_model_state'])
        print(f"✓ Loaded best accuracy model state")
    elif 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ Loaded model state dict")
    else:
        print(f"❌ No valid model state found in checkpoint")
        return None
    
    model.eval()
    
    # Get test loader
    test_loader, class_names = get_test_loader()
    print(f"✓ Test dataset loaded: {len(test_loader.dataset)} images")
    print(f"✓ Classes: {class_names}\n")
    
    # Perform testing
    all_labels = []
    all_predictions = []
    all_probabilities = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc='Testing'):
            inputs = inputs.to(device)
            outputs = model(inputs)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(probabilities, dim=1)
            
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_predictions)
    precision = precision_score(all_labels, all_predictions, average='binary', zero_division=0)
    recall = recall_score(all_labels, all_predictions, average='binary', zero_division=0)
    f1 = f1_score(all_labels, all_predictions, average='binary', zero_division=0)
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_predictions)
    tn, fp, fn, tp = cm.ravel()
    
    # Specificity (True Negative Rate)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    # ROC Curve and AUC
    fpr, tpr, thresholds = roc_curve(all_labels, all_probabilities[:, 1])
    roc_auc = auc(fpr, tpr)
    
    # Print results
    print(f"\n{'='*70}")
    print(f"📊 TEST RESULTS - {model_name.upper()}")
    print(f"{'='*70}")
    print(f"Accuracy:          {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision:         {precision:.4f}")
    print(f"🏥 Recall (Sens):  {recall:.4f}  ← Medical AI Priority")
    print(f"Specificity (TNR): {specificity:.4f}")
    print(f"F1 Score:          {f1:.4f}")
    print(f"ROC AUC:           {roc_auc:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  TN: {tn:4d}  |  FP: {fp:4d}")
    print(f"  FN: {fn:4d}  |  TP: {tp:4d}")
    print(f"{'='*70}\n")
    
    # Save metrics to JSON
    metrics = {
        'model_name': model_name,
        'checkpoint_type': checkpoint_type,
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'specificity': float(specificity),
        'f1_score': float(f1),
        'roc_auc': float(roc_auc),
        'confusion_matrix': {
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
            'tp': int(tp)
        },
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    
    metrics_path = checkpoint_dir / f'test_metrics_{checkpoint_type}.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"💾 Metrics saved to: {metrics_path}")
    
    # Plot 1: Confusion Matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
               xticklabels=class_names,
               yticklabels=class_names,
               annot_kws={'size': 16})
    plt.title(f'Confusion Matrix - {model_name.upper()}\n({checkpoint_type})', 
             fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    
    # Add percentages
    for i in range(2):
        for j in range(2):
            total = cm.sum()
            percentage = cm[i, j] / total * 100
            plt.text(j + 0.5, i + 0.7, f'({percentage:.1f}%)', 
                    ha='center', va='center', fontsize=10, color='gray')
    
    plt.tight_layout()
    confusion_matrix_path = plots_dir / f'confusion_matrix_{checkpoint_type}.png'
    plt.savefig(confusion_matrix_path, dpi=150)
    plt.close()
    print(f"✓ Confusion matrix saved: {confusion_matrix_path}")
    
    # Plot 2: ROC Curve
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
            label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate (Recall)', fontsize=12)
    plt.title(f'ROC Curve - {model_name.upper()}\n({checkpoint_type})', 
             fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    roc_curve_path = plots_dir / f'roc_curve_{checkpoint_type}.png'
    plt.savefig(roc_curve_path, dpi=150)
    plt.close()
    print(f"✓ ROC curve saved: {roc_curve_path}")
    
    # Plot 3: Metrics Bar Chart
    plt.figure(figsize=(10, 6))
    metric_names = ['Accuracy', 'Precision', 'Recall\n(Sensitivity)', 'Specificity', 'F1 Score', 'ROC AUC']
    metric_values = [accuracy, precision, recall, specificity, f1, roc_auc]
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
    
    bars = plt.bar(metric_names, metric_values, color=colors, alpha=0.8, edgecolor='black')
    plt.ylim([0, 1])
    plt.ylabel('Score', fontsize=12)
    plt.title(f'Performance Metrics - {model_name.upper()}\n({checkpoint_type})', 
             fontsize=14, fontweight='bold')
    plt.grid(True, axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, metric_values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{value:.4f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    metrics_bar_path = plots_dir / f'metrics_bar_{checkpoint_type}.png'
    plt.savefig(metrics_bar_path, dpi=150)
    plt.close()
    print(f"✓ Metrics bar chart saved: {metrics_bar_path}")
    
    print(f"\n✅ Testing complete for {model_name.upper()}\n")
    
    return metrics

def test_all_models(checkpoint_type='best_acc', device=None):
    """
    Test all available models using specified checkpoint type
    
    Args:
        checkpoint_type: Type of checkpoint to use ('best_acc', 'best_loss', 'best_recall', 'best')
        device: Device to run on (None = auto-detect)
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"\n{'#'*70}")
    print(f"# 🧪 TESTING ALL MODELS")
    print(f"# Checkpoint Type: {checkpoint_type}.pth")
    print(f"# Device: {device.upper()}")
    print(f"{'#'*70}\n")
    
    checkpoint_dir = Path('checkpoints')
    available_models = [d.name for d in checkpoint_dir.iterdir() if d.is_dir()]
    
    print(f"Found {len(available_models)} models: {available_models}\n")
    
    all_results = {}
    
    for model_name in available_models:
        metrics = test_single_model(model_name, checkpoint_type, device)
        if metrics:
            all_results[model_name] = metrics
    
    # Summary comparison
    if all_results:
        print(f"\n{'#'*70}")
        print(f"# 📊 ALL MODELS COMPARISON ({checkpoint_type})")
        print(f"{'#'*70}\n")
        print(f"{'Model':<20} {'Accuracy':<10} {'Recall':<10} {'Precision':<10} {'F1':<10} {'AUC':<10}")
        print(f"{'-'*70}")
        
        for model_name, metrics in sorted(all_results.items()):
            print(f"{model_name:<20} {metrics['accuracy']:<10.4f} {metrics['recall']:<10.4f} "
                  f"{metrics['precision']:<10.4f} {metrics['f1_score']:<10.4f} {metrics['roc_auc']:<10.4f}")
        
        print(f"{'-'*70}")
        
        # Find best models
        best_accuracy = max(all_results.items(), key=lambda x: x[1]['accuracy'])
        best_recall = max(all_results.items(), key=lambda x: x[1]['recall'])
        best_auc = max(all_results.items(), key=lambda x: x[1]['roc_auc'])
        
        print(f"\n🏆 Best Accuracy:  {best_accuracy[0]:<20} ({best_accuracy[1]['accuracy']:.4f})")
        print(f"🏥 Best Recall:    {best_recall[0]:<20} ({best_recall[1]['recall']:.4f}) ← Medical Priority")
        print(f"📈 Best ROC AUC:   {best_auc[0]:<20} ({best_auc[1]['roc_auc']:.4f})")
        print(f"{'#'*70}\n")
        
        # Save comparison results
        comparison_data = {
            'checkpoint_type': checkpoint_type,
            'device': device,
            'num_models': len(all_results),
            'results': all_results,
            'best_models': {
                'accuracy': {'model': best_accuracy[0], 'score': best_accuracy[1]['accuracy']},
                'recall': {'model': best_recall[0], 'score': best_recall[1]['recall']},
                'roc_auc': {'model': best_auc[0], 'score': best_auc[1]['roc_auc']}
            },
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        comparison_path = checkpoint_dir / f'all_models_comparison_{checkpoint_type}.json'
        with open(comparison_path, 'w') as f:
            json.dump(comparison_data, f, indent=4)
        print(f"💾 Comparison results saved to: {comparison_path}\n")
    
    print(f"✅ ALL TESTING COMPLETE!\n")

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Test all models using best accuracy checkpoint')
    parser.add_argument('--model', type=str, help='Test specific model only (e.g., alexnet)')
    parser.add_argument('--checkpoint', type=str, default='best_acc', 
                       choices=['best_acc', 'best_loss', 'best_recall', 'best'],
                       help='Checkpoint type to use (default: best_acc)')
    parser.add_argument('--device', type=str, choices=['cuda', 'cpu'], 
                       help='Device to use (default: auto-detect)')
    
    args = parser.parse_args()
    
    if args.model:
        # Test single model
        test_single_model(args.model, args.checkpoint, args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    else:
        # Test all models
        test_all_models(args.checkpoint, args.device)

"""
Base Trainer Class with Checkpoint Support
Provides checkpoint saving/loading functionality for all models
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time
import json
import os
from pathlib import Path
import copy
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

class BaseTrainer:
    """
    Base trainer class with checkpoint support for skin cancer classification models
    
    Features:
    - Automatic checkpoint saving
    - Resume training from checkpoint
    - Best model tracking
    - Training history logging
    - Early stopping support
    """
    
    def __init__(self, model_name, model, device='cuda', checkpoint_dir='checkpoints'):
        """
        Initialize the trainer
        
        Args:
            model_name: Name of the model (e.g., 'alexnet', 'resnet18')
            model: PyTorch model instance
            device: Device to use ('cuda' or 'cpu')
            checkpoint_dir: Directory to save checkpoints
        """
        self.model_name = model_name
        self.model = model
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.model.to(self.device)
        
        # Checkpoint directory
        self.checkpoint_dir = Path(checkpoint_dir) / model_name
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Training state
        self.current_epoch = 0
        self.best_val_acc = 0.0
        self.best_val_loss = float('inf')  # For medical AI: track best loss
        self.best_model_state = None
        self.best_loss_model_state = None  # Medical AI: best loss model
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_recall': [],  # Track recall for medical AI
            'val_precision': [],  # Track precision
            'lr': []
        }
        
        # Early stopping state
        self.patience_counter = 0
        self.early_stopped = False
        self.best_loss_for_patience = float('inf')
        
        # Hyperparameter tuning state
        self.tuning_state = {
            'active': False,
            'current_lr_index': 0,
            'learning_rates': [],
            'tuning_epochs': 10,
            'results': {},
            'completed_lrs': []
        }
        
        # Training completion state
        self.training_completed = False
        
        # Optimizer and scheduler (to be set during training)
        self.optimizer = None
        self.scheduler = None
        self.criterion = nn.CrossEntropyLoss()
        
    def save_checkpoint(self, epoch, is_best_acc=False, is_best_loss=False, early_stopping_state=None):
        """
        Save training checkpoint (Medical AI Enhanced)
        
        Args:
            epoch: Current epoch number
            is_best_acc: Whether this has the best validation accuracy
            is_best_loss: Whether this has the best (lowest) validation loss
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_acc': self.best_val_acc,
            'best_val_loss': self.best_val_loss,
            'history': self.history,
            'best_model_state': self.best_model_state,
            'best_loss_model_state': self.best_loss_model_state,
            'tuning_state': self.tuning_state,  # Save tuning state
            'training_completed': self.training_completed  # Save completion state
        }
        
        # Add early stopping state if provided
        if early_stopping_state is not None:
            checkpoint['early_stopping'] = early_stopping_state
        
        # Save latest checkpoint
        latest_path = self.checkpoint_dir / 'checkpoint_latest.pth'
        torch.save(checkpoint, latest_path)
        print(f"Checkpoint saved: {latest_path}")
        
        # Save best accuracy checkpoint (Mathematical Winner)
        if is_best_acc:
            best_acc_path = self.checkpoint_dir / 'checkpoint_best_acc.pth'
            torch.save(checkpoint, best_acc_path)
            print(f"✓ Best Accuracy checkpoint saved: {best_acc_path} (Val Acc: {self.best_val_acc:.4f})")
        
        # Save best loss checkpoint (Stable Performance)
        if is_best_loss:
            best_loss_path = self.checkpoint_dir / 'checkpoint_best_loss.pth'
            torch.save(checkpoint, best_loss_path)
            print(f"✓ Best Loss checkpoint saved: {best_loss_path} (Val Loss: {self.best_val_loss:.4f})")
        
        # Save training history as JSON
        history_path = self.checkpoint_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=4)
    
    def load_checkpoint(self, checkpoint_path=None):
        """
        Load checkpoint to resume training with fallback priority
        
        Args:
            checkpoint_path: Path to checkpoint file (default: latest checkpoint with fallback)
            
        Returns:
            bool: True if checkpoint loaded successfully, False otherwise
        """
        if checkpoint_path is None:
            # Priority order for checkpoint fallback
            checkpoint_candidates = [
                ('checkpoint_latest.pth', 'Latest'),
                ('checkpoint_best_loss.pth', 'Final Training - Best Loss'),
                ('checkpoint_best_acc.pth', 'Final Training - Best Accuracy'),
                ('checkpoint_tuning_lr_0.00001.pth', 'Tuning LR 0.00001 Complete'),
                ('checkpoint_tuning_lr_0.0001.pth', 'Tuning LR 0.0001 Complete'),
                ('checkpoint_tuning_lr_0.001.pth', 'Tuning LR 0.001 Complete'),
            ]
            
            checkpoint_path = None
            checkpoint_type = None
            
            for filename, description in checkpoint_candidates:
                candidate_path = self.checkpoint_dir / filename
                if candidate_path.exists():
                    checkpoint_path = candidate_path
                    checkpoint_type = description
                    break
            
            if checkpoint_path is None:
                print(f"No checkpoint found in {self.checkpoint_dir}")
                return False
            
            if checkpoint_type != 'Latest':
                print(f"⚠️  checkpoint_latest.pth not found, using fallback:")
                print(f"   Loading: {checkpoint_path.name} ({checkpoint_type})")
        
        checkpoint_path = Path(checkpoint_path)
        
        if not checkpoint_path.exists():
            print(f"No checkpoint found at {checkpoint_path}")
            return False
        
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Restore model state
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Restore training state
        self.current_epoch = checkpoint['epoch']
        self.best_val_acc = checkpoint['best_val_acc']
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self.history = checkpoint['history']
        self.best_model_state = checkpoint['best_model_state']
        self.best_loss_model_state = checkpoint.get('best_loss_model_state')
        
        # Restore tuning state if present
        if 'tuning_state' in checkpoint:
            self.tuning_state = checkpoint['tuning_state']
        
        # Restore training completion state
        if 'training_completed' in checkpoint:
            self.training_completed = checkpoint['training_completed']
        
        # Optimizer and scheduler will be restored after they're created
        self.checkpoint_data = checkpoint
        
        print(f"Checkpoint loaded: Epoch {self.current_epoch}, Best Val Acc: {self.best_val_acc:.4f}")
        if self.tuning_state['active']:
            print(f"  Tuning in progress: {len(self.tuning_state['completed_lrs'])}/{len(self.tuning_state['learning_rates'])} LRs tested")
        return True
    
    def restore_optimizer_scheduler(self):
        """Restore optimizer and scheduler state after they're created"""
        if hasattr(self, 'checkpoint_data'):
            if self.optimizer and 'optimizer_state_dict' in self.checkpoint_data:
                self.optimizer.load_state_dict(self.checkpoint_data['optimizer_state_dict'])
            
            if self.scheduler and self.checkpoint_data.get('scheduler_state_dict'):
                self.scheduler.load_state_dict(self.checkpoint_data['scheduler_state_dict'])
            
            delattr(self, 'checkpoint_data')
    
    def train_epoch(self, train_loader, epoch_info=''):
        """
        Train for one epoch
        
        Args:
            train_loader: DataLoader for training data
            epoch_info: Optional epoch information to display in progress bar
            
        Returns:
            tuple: (average_loss, accuracy)
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # Progress bar for training
        desc = f'Training {epoch_info}' if epoch_info else 'Training'
        pbar = tqdm(train_loader, desc=desc, leave=True)
        
        for inputs, labels in pbar:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            # Zero the parameter gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            
            # Backward pass and optimize
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{correct/total:.4f}'})
        
        pbar.close()
        epoch_loss = running_loss / total
        epoch_acc = correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self, val_loader, epoch_info=''):
        """
        Validate the model with medical AI metrics
        
        Args:
            val_loader: DataLoader for validation data
            epoch_info: Optional epoch information to display in progress bar
            
        Returns:
            dict: Dictionary with loss, accuracy, recall, and precision
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # For medical metrics (assuming class 1 = malignant)
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        true_negatives = 0
        
        # Progress bar for validation
        desc = f'Validation {epoch_info}' if epoch_info else 'Validation'
        pbar = tqdm(val_loader, desc=desc, leave=True)
        
        with torch.no_grad():
            for inputs, labels in pbar:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                # Calculate confusion matrix components
                for pred, true in zip(predicted, labels):
                    if pred == 1 and true == 1:
                        true_positives += 1
                    elif pred == 1 and true == 0:
                        false_positives += 1
                    elif pred == 0 and true == 1:
                        false_negatives += 1
                    elif pred == 0 and true == 0:
                        true_negatives += 1
                
                # Update progress bar
                pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{correct/total:.4f}'})
        
        pbar.close()
        epoch_loss = running_loss / total
        epoch_acc = correct / total
        
        # Calculate medical metrics
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
        
        return {
            'loss': epoch_loss,
            'accuracy': epoch_acc,
            'recall': recall,  # Sensitivity - MOST IMPORTANT for medical AI
            'precision': precision
        }
    
    def hyperparameter_tuning(self, train_loader, val_loader, learning_rates, 
                             tuning_epochs=10, optimizer_type='adam', patience=3, resume=False):
        """
        Perform hyperparameter tuning to find best learning rate
        NOW WITH CHECKPOINT SUPPORT - Can stop and resume anytime!
        
        Args:
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            learning_rates: List of learning rates to test
            tuning_epochs: Number of epochs for each LR test (default: 10)
            optimizer_type: Type of optimizer ('adam' or 'sgd')
            patience: Early stopping patience for each LR (default: 3)
            resume: Whether to resume from previous tuning checkpoint
            
        Returns:
            best_lr: Best learning rate based on validation loss
        """
        print(f"\n{'='*70}")
        print(f"🔍 HYPERPARAMETER TUNING: {self.model_name}")
        print(f"{'='*70}")
        print(f"Testing Learning Rates: {learning_rates}")
        print(f"Tuning Epochs per LR: {tuning_epochs}")
        print(f"{'='*70}\n")
        
        # Initialize or restore tuning state
        if resume and self.tuning_state['active']:
            print(f"📂 Resuming hyperparameter tuning from checkpoint...")
            print(f"   Completed LRs: {self.tuning_state['completed_lrs']}")
            print(f"   Starting from LR index: {self.tuning_state['current_lr_index']}\n")
            results = self.tuning_state['results']
            start_lr_index = self.tuning_state['current_lr_index']
        else:
            results = {}
            start_lr_index = 0
            self.tuning_state = {
                'active': True,
                'current_lr_index': 0,
                'learning_rates': learning_rates,
                'tuning_epochs': tuning_epochs,
                'results': {},
                'completed_lrs': []
            }
        
        for lr_index in range(start_lr_index, len(learning_rates)):
            lr = learning_rates[lr_index]
            self.tuning_state['current_lr_index'] = lr_index
            
            print(f"\n{'─'*70}")
            print(f"Testing LR [{lr_index+1}/{len(learning_rates)}] = {lr}")
            print(f"{'─'*70}")
            
            # Reset model to initial state (skip if resuming same LR)
            if not (resume and lr_index == start_lr_index and lr in results):
                self.model.apply(self._reset_weights)
                self.current_epoch = 0
                self.best_val_loss = float('inf')
                self.history = {
                    'train_loss': [],
                    'train_acc': [],
                    'val_loss': [],
                    'val_acc': [],
                    'val_recall': [],
                    'val_precision': [],
                    'lr': []
                }
            
            # Setup optimizer with current LR
            if optimizer_type.lower() == 'adam':
                self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
            else:
                self.optimizer = optim.SGD(self.model.parameters(), lr=lr, 
                                          momentum=0.9, weight_decay=1e-4)
            
            self.scheduler = None  # No scheduler during tuning
            
            # Initialize early stopping variables for this LR
            best_val_loss_for_lr = float('inf')
            epochs_without_improvement = 0
            
            # Determine starting epoch for this LR
            start_epoch = 0
            if resume and lr_index == start_lr_index:
                # Check if we have checkpoint data for current epoch
                checkpoint_path = self.checkpoint_dir / 'checkpoint_latest.pth'
                if checkpoint_path.exists():
                    checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
                    if 'epoch' in checkpoint:
                        # Resume from next epoch after saved checkpoint (epoch is 0-indexed, so add 1)
                        start_epoch = checkpoint['epoch'] + 1
                        print(f"   📂 Resuming from epoch {start_epoch+1}/{tuning_epochs}\n")
                    # Restore early stopping state if available
                    if 'early_stopping' in checkpoint:
                        best_val_loss_for_lr = checkpoint['early_stopping'].get('best_val_loss', float('inf'))
                        epochs_without_improvement = checkpoint['early_stopping'].get('epochs_without_improvement', 0)
            
            # Initialize variables in case loop doesn't execute (already completed)
            val_loss = self.best_val_loss if self.best_val_loss != float('inf') else 0.0
            val_acc = self.best_val_acc
            val_precision = 0.0
            
            # Train for tuning_epochs
            for epoch in range(start_epoch, tuning_epochs):
                self.current_epoch = epoch
                
                # Epoch info for progress bars
                epoch_info = f"[Epoch {epoch+1}/{tuning_epochs}, LR={lr:.2e}]"
                
                # Train
                train_loss, train_acc = self.train_epoch(train_loader, epoch_info)
                
                # Validate
                val_metrics = self.validate(val_loader, epoch_info)
                val_loss = val_metrics['loss']
                val_acc = val_metrics['accuracy']
                val_recall = val_metrics['recall']
                val_precision = val_metrics['precision']
                
                # Track best validation loss
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                
                # Early stopping check for this LR
                if val_loss < best_val_loss_for_lr:
                    best_val_loss_for_lr = val_loss
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                
                # Store history
                self.history['train_loss'].append(train_loss)
                self.history['val_loss'].append(val_loss)
                
                # Print epoch summary with clear separation
                print(f"\n{'─'*80}")
                print(f"LR {lr:.2e} - Epoch [{epoch+1}/{tuning_epochs}]")
                print(f"  Train → Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")
                print(f"  Val   → Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | Recall: {val_recall:.4f} | Prec: {val_precision:.4f}")
                if epochs_without_improvement > 0:
                    print(f"  ⏳ Patience: {epochs_without_improvement}/{patience} (Best: {best_val_loss_for_lr:.4f})")
                print(f"{'─'*80}")
                
                # Save checkpoint after each epoch during tuning (include early stopping state)
                self.save_checkpoint(epoch,
                                   early_stopping_state={'best_val_loss': best_val_loss_for_lr,
                
                                                        'epochs_without_improvement': epochs_without_improvement})
                # Early stopping: break if no improvement for 'patience' epochs
                if epochs_without_improvement >= patience:
                    print(f"\n⚠️  Early stopping triggered for LR={lr:.2e} (no improvement for {patience} epochs)")
                    break
            
            # Store results for this LR
            # Calculate avg_val_loss safely (avoid division by zero if loop didn't execute)
            avg_val_loss = (sum(self.history['val_loss']) / len(self.history['val_loss']) 
                           if len(self.history['val_loss']) > 0 
                           else val_loss)
            
            results[lr] = {
                'final_val_loss': val_loss,
                'best_val_loss': self.best_val_loss,
                'avg_val_loss': avg_val_loss,
                'final_val_acc': val_acc,
                'final_val_recall': val_recall,
                'final_val_precision': val_precision
            }
            self.tuning_state['results'] = results
            self.tuning_state['completed_lrs'].append(lr)
            
            print(f"  ✓ LR={lr}: Best Val Loss = {self.best_val_loss:.4f}, "
                  f"Final Val Loss = {val_loss:.4f}")
            
            # Save checkpoint after completing this LR with specific name
            checkpoint_lr = {
                'epoch': tuning_epochs-1,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'learning_rate': lr,
                'best_val_loss': self.best_val_loss,
                'final_val_loss': val_loss,
                'final_val_acc': val_acc,
                'final_val_recall': val_recall,
                'tuning_state': self.tuning_state
            }
            lr_checkpoint_path = self.checkpoint_dir / f'checkpoint_tuning_lr_{lr}.pth'
            torch.save(checkpoint_lr, lr_checkpoint_path)
            print(f"  💾 Saved tuning checkpoint: {lr_checkpoint_path.name}")
            
            # Also save to latest
        
        # Mark tuning as complete
        self.tuning_state['active'] = False
        
        # Save checkpoint with tuning_state marked as complete
        
        # Find best LR based on best validation loss
        best_lr = min(results.keys(), key=lambda k: results[k]['best_val_loss'])
        
        # Save hyperparameter tuning results to JSON
        tuning_results_path = self.checkpoint_dir / 'hyperparameter_tuning_results.json'
        tuning_summary = {
            'best_learning_rate': best_lr,
            'learning_rates_tested': learning_rates,
            'tuning_epochs_per_lr': tuning_epochs,
            'results': {str(lr): results[lr] for lr in learning_rates}
        }
        with open(tuning_results_path, 'w') as f:
            json.dump(tuning_summary, f, indent=4)
        print(f"📁 Hyperparameter tuning results saved to: {tuning_results_path}")
        
        print(f"\n{'='*70}")
        print(f"📊 HYPERPARAMETER TUNING RESULTS")
        print(f"{'='*70}")
        for lr in learning_rates:
            indicator = "🏆 BEST" if lr == best_lr else "   "
            print(f"{indicator} LR={lr:7.5f}: "
                  f"Best Loss={results[lr]['best_val_loss']:.4f}, "
                  f"Avg Loss={results[lr]['avg_val_loss']:.4f}")
        print(f"{'='*70}")
        print(f"✅ Selected Best Learning Rate: {best_lr}")
        print(f"{'='*70}\n")
        
        return best_lr
    
    def _reset_weights(self, m):
        """Reset model weights for hyperparameter tuning"""
        if hasattr(m, 'reset_parameters'):
            m.reset_parameters()
    
    def train_with_tuning(self, train_loader, val_loader, 
                         learning_rates=[0.001, 0.0005, 0.0001, 0.00005, 0.00001],
                         tuning_epochs=10, final_epochs=30,
                         optimizer_type='adam', tuning_patience=3, final_patience=6, resume=False):
        """
        Complete training workflow with hyperparameter tuning
        NOW WITH CHECKPOINT SUPPORT - Can stop and resume anytime!
        
        Step 1: Train with each LR for tuning_epochs (default: 10)
        Step 2: Select best LR based on validation loss
        Step 3: Train from scratch with best LR for final_epochs (default: 30)
        Step 4: Plot training history
        
        Args:
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            learning_rates: List of LRs to test (default: [0.001, 0.0005, 0.0001, 0.00005, 0.00001])
            tuning_epochs: Epochs for hyperparameter tuning (default: 10)
            final_epochs: Epochs for final training with best LR (default: 30)
            optimizer_type: Type of optimizer ('adam' or 'sgd')
            tuning_patience: Early stopping patience during tuning (default: 3)
            final_patience: Early stopping patience for final training (default: 6)
            resume: Resume from checkpoint (supports both tuning and final training)
        """
        print(f"\n{'#'*70}")
        print(f"# AUTOMATED TRAINING WITH HYPERPARAMETER TUNING")
        print(f"# Model: {self.model_name}")
        print(f"{'#'*70}\n")
        
        # Check if training is already completed
        if resume:
            checkpoint_path = self.checkpoint_dir / 'checkpoint_latest.pth'
            if checkpoint_path.exists():
                checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
                if checkpoint.get('training_completed', False):
                    print("\n" + "="*70)
                    print("✅ TRAINING ALREADY COMPLETED FOR THIS MODEL!")
                    print("="*70)
                    print(f"This model has finished all training and testing.")
                    print(f"Checkpoints are saved in: {self.checkpoint_dir}")
                    print(f"\nTo retrain from scratch, delete the checkpoint files or use --no-resume")
                    print("="*70 + "\n")
                    return
        
        # Check if we need to resume tuning or go straight to final training
        tuning_completed = False
        if resume:
            checkpoint_path = self.checkpoint_dir / 'checkpoint_latest.pth'
            if checkpoint_path.exists():
                checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
                if 'tuning_state' in checkpoint:
                    self.tuning_state = checkpoint['tuning_state']
                    
                    current_saved_epoch = checkpoint.get('epoch', 0)
                    
                    if self.tuning_state['active']:
                        print("📂 Resuming from hyperparameter tuning phase...\n")
                    else:
                        print("📂 Tuning complete, resuming final training...\n")
                        tuning_completed = True
                
                # Additional check: if current_epoch is high, tuning must be done
                current_saved_epoch = checkpoint.get('epoch', 0)
                if current_saved_epoch >= tuning_epochs * len(learning_rates):
                    tuning_completed = True
                    if not self.tuning_state or self.tuning_state['active']:
                        print(f"⚠️  Detected final training phase (epoch {current_saved_epoch+1}), marking tuning as complete\n")
                        self.tuning_state = {
                            'active': False,
                            'completed_lrs': learning_rates,
                            'results': {}
                        }
        
        # Step 1 & 2: Hyperparameter tuning (skip if already completed)
        if not tuning_completed and (not resume or self.tuning_state['active'] or not self.tuning_state.get('completed_lrs')):
            best_lr = self.hyperparameter_tuning(
                train_loader=train_loader,
                val_loader=val_loader,
                learning_rates=learning_rates,
                tuning_epochs=tuning_epochs,
                optimizer_type=optimizer_type,
                patience=tuning_patience,
                resume=resume
            )
        else:
            # Tuning already completed, use saved best LR
            if self.tuning_state.get('results') and len(self.tuning_state['results']) > 0:
                results = self.tuning_state['results']
                best_lr = min(results.keys(), key=lambda k: results[k]['best_val_loss'])
                print(f"\n✅ Using previously selected best LR: {best_lr}\n")
            else:
                # Fallback: try to load from hyperparameter_tuning_results.json
                tuning_results_file = self.checkpoint_dir / 'hyperparameter_tuning_results.json'
                if tuning_results_file.exists():
                    with open(tuning_results_file, 'r') as f:
                        tuning_data = json.load(f)
                    best_lr = tuning_data.get('best_learning_rate')
                    print(f"\n✅ Loaded best LR from results file: {best_lr}\n")
                else:
                    # Last resort: use first LR from list
                    best_lr = learning_rates[0]
                    print(f"\n⚠️  No tuning results found, using default LR: {best_lr}\n")
        
        # Step 3: Final training with best LR
        print(f"\n{'#'*70}")
        print(f"# FINAL TRAINING WITH BEST LR = {best_lr}")
        print(f"{'#'*70}\n")
        
        # Check if we should resume final training or start fresh
        should_resume_final = False
        if resume and tuning_completed:
            # Tuning is done, check if final training already started
            checkpoint_path = self.checkpoint_dir / 'checkpoint_latest.pth'
            if checkpoint_path.exists():
                checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
                # Check current epoch - if > tuning epochs, we're in final training
                current_saved_epoch = checkpoint.get('epoch', 0)
                if current_saved_epoch >= tuning_epochs * len(learning_rates):
                    should_resume_final = True
                    print(f"📂 Resuming final training from checkpoint (epoch {current_saved_epoch + 1})...\n")
                # Also check if we have training history (indicates final training started)
                elif checkpoint.get('history') and len(checkpoint['history'].get('train_loss', [])) > 0:
                    should_resume_final = True
                    print("📂 Resuming final training from checkpoint...\n")
        
        # Reset model for final training (only if not resuming)
        if not should_resume_final:
            self.model.apply(self._reset_weights)
            self.current_epoch = 0
            self.best_val_acc = 0.0
            self.best_val_loss = float('inf')
            self.best_model_state = None
            self.best_loss_model_state = None
            self.history = {
                'train_loss': [],
                'train_acc': [],
                'val_loss': [],
                'val_acc': [],
                'val_recall': [],
                'val_precision': [],
                'lr': []
            }
            self.patience_counter = 0
            self.early_stopped = False
            self.best_loss_for_patience = float('inf')
        
        # Train with best LR (no scheduler, fixed LR)
        self.train(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=final_epochs,
            learning_rate=best_lr,
            optimizer_type=optimizer_type,
            scheduler_type=None,  # No scheduler - use fixed best LR
            reduce_on_plateau=False,  # No scheduler for final training
            patience=final_patience,
            resume=should_resume_final
        )
        
        print(f"\n{'#'*70}")
        print(f"# ✅ TRAINING COMPLETE!")
        print(f"# Best LR: {best_lr}")
        print(f"# Best Loss: {self.best_val_loss:.4f}")
        print(f"# Best Accuracy: {self.best_val_acc:.4f}")
        print(f"{'#'*70}\n")
        
        # Save final training results summary
        final_training_results = {
            'best_learning_rate': best_lr,
            'best_val_accuracy': self.best_val_acc,
            'best_val_loss': self.best_val_loss,
            'total_epochs': final_epochs,
            'early_stopped': self.early_stopped,
            'final_epoch': self.current_epoch
        }
        final_results_path = self.checkpoint_dir / 'final_training_results.json'
        with open(final_results_path, 'w') as f:
            json.dump(final_training_results, f, indent=4)
        print(f"💾 Final training results saved to: {final_results_path}")
        
        # Step 4: Plot training history
        self.plot_training_history()
        
        # Mark training as completed and save final checkpoint
        self.training_completed = True
        self.save_checkpoint(
            epoch=self.current_epoch,
            is_best_acc=False,
            is_best_loss=False,
        )
        
        print(f"\n{'='*70}")
        print(f"🎉 ALL TRAINING AND TESTING COMPLETED!")
        print(f"{'='*70}")
        print(f"Model: {self.model_name}")
        print(f"Checkpoints saved in: {self.checkpoint_dir}")
        print(f"{'='*70}\n")
    
    def train(self, train_loader, val_loader, num_epochs, learning_rate, 
              optimizer_type='adam', scheduler_type='step', resume=False, patience=10,
              reduce_on_plateau=False, plateau_patience=3, plateau_factor=0.5):
        """
        Complete training loop with checkpoint support and early stopping
        
        Args:
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            num_epochs: Total number of epochs to train
            learning_rate: Learning rate
            optimizer_type: Type of optimizer ('adam' or 'sgd')
            scheduler_type: Type of scheduler ('step', 'cosine', or None)
            resume: Whether to resume from checkpoint
            patience: Number of epochs to wait for improvement before early stopping (default: 10)
                     Set to None or 0 to disable early stopping
            reduce_on_plateau: Whether to reduce LR when validation loss plateaus (default: True)
            plateau_patience: Number of epochs to wait before reducing LR (default: 3)
            plateau_factor: Factor to multiply LR by when reducing (default: 0.5)
        """
        # Setup optimizer
        if optimizer_type.lower() == 'adam':
            self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        else:
            self.optimizer = optim.SGD(self.model.parameters(), lr=learning_rate, 
                                      momentum=0.9, weight_decay=1e-4)
        
        # Setup scheduler
        # Use ReduceLROnPlateau if enabled (overrides scheduler_type)
        if reduce_on_plateau:
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=plateau_factor, 
                patience=plateau_patience, min_lr=1e-7
            )
            scheduler_info = f'ReduceLROnPlateau (patience={plateau_patience}, factor={plateau_factor})'
        elif scheduler_type == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.1)
            scheduler_info = 'StepLR'
        elif scheduler_type == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=num_epochs)
            scheduler_info = 'CosineAnnealingLR'
        else:
            scheduler_info = 'None'
        
        # Resume from checkpoint if requested
        if resume:
            self.load_checkpoint()
            self.restore_optimizer_scheduler()
        
        print(f"\n{'='*60}")
        print(f"Training {self.model_name}")
        print(f"Device: {self.device}")
        print(f"Optimizer: {optimizer_type}, LR: {learning_rate}")
        print(f"LR Scheduler: {scheduler_info}")
        print(f"Early Stopping: {'Enabled (Patience=' + str(patience) + ')' if patience else 'Disabled'}")
        print(f"Starting from epoch: {self.current_epoch + 1}")
        print(f"{'='*60}\n")
        
        start_time = time.time()
        
        # Training loop
        for epoch in range(self.current_epoch, num_epochs):
            epoch_start = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch(train_loader)
            
            # Validate (returns dict with medical metrics)
            val_metrics = self.validate(val_loader)
            val_loss = val_metrics['loss']
            val_acc = val_metrics['accuracy']
            val_recall = val_metrics['recall']
            val_precision = val_metrics['precision']
            
            # Update learning rate
            if self.scheduler:
                # ReduceLROnPlateau needs validation loss, others don't
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['val_recall'].append(val_recall)
            self.history['val_precision'].append(val_precision)
            self.history['lr'].append(current_lr)
            
            # Check if best models (track all three criteria)
            is_best_acc = val_acc > self.best_val_acc
            is_best_loss = val_loss < self.best_val_loss
            
            # Update best states
            if is_best_acc:
                self.best_val_acc = val_acc
                self.best_model_state = copy.deepcopy(self.model.state_dict())
            
            if is_best_loss:
                self.best_val_loss = val_loss
                self.best_loss_model_state = copy.deepcopy(self.model.state_dict())
            
            
            # Early stopping check (monitor validation loss)
            if patience and patience > 0:
                if val_loss < self.best_loss_for_patience:
                    self.best_loss_for_patience = val_loss
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1
                    
                if self.patience_counter >= patience:
                    print(f"\n{'='*60}")
                    print(f"Early stopping triggered after {self.current_epoch + 1} epochs")
                    print(f"No improvement in validation loss for {patience} epochs")
                    print(f"Best validation loss: {self.best_loss_for_patience:.4f}")
                    print(f"{'='*60}\n")
                    self.early_stopped = True
            
            # Update current epoch
            self.current_epoch = epoch + 1
            
            # Save checkpoint (with medical AI flags)
            self.save_checkpoint(self.current_epoch, 
                               is_best_acc=is_best_acc,
                               is_best_loss=is_best_loss)
            
            # Print progress with medical metrics
            epoch_time = time.time() - epoch_start
            best_flags = []
            if is_best_acc: best_flags.append('BEST_ACC')
            if is_best_loss: best_flags.append('BEST_LOSS')
            
            # Add patience counter to output
            patience_info = f"Patience: {self.patience_counter}/{patience}" if patience else ""
            
            # Print epoch summary with clear separation
            print(f"\n{'─'*80}")
            print(f"Epoch [{self.current_epoch}/{num_epochs}] LR: {current_lr:.2e}")
            print(f"  Train → Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")
            print(f"  Val   → Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | Recall: {val_recall:.4f} | Prec: {val_precision:.4f}")
            print(f"  Time: {epoch_time:.2f}s | {patience_info} {' '.join(best_flags) if best_flags else ''}")
            print(f"{'─'*80}")
            
            # Break if early stopping triggered
            if self.early_stopped:
                break
        
        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"Training completed in {total_time/60:.2f} minutes")
        if self.early_stopped:
            print(f"Stopped early at epoch {self.current_epoch} (Patience: {patience})")
        else:
            print(f"Completed all {num_epochs} epochs")
        print(f"Best validation accuracy: {self.best_val_acc:.4f}")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print(f"{'='*60}\n")
        
        # Print recommendation
        print("📋 CHECKPOINT SELECTION GUIDE:")
        print(f"  checkpoint_best_loss.pth       Stable Performance (Loss: {self.best_val_loss:.4f})")
        print(f"  checkpoint_best_acc.pth        Best Accuracy (Acc: {self.best_val_acc:.4f})")
        print()
    
    def load_best_model(self):
        """Load the best model from training"""
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print("Best model loaded")
        else:
            # Try to load from checkpoint
            best_checkpoint = self.checkpoint_dir / 'checkpoint_best.pth'
            if best_checkpoint.exists():
                checkpoint = torch.load(best_checkpoint, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.best_val_acc = checkpoint['best_val_acc']
                print(f"Best model loaded from checkpoint (Val Acc: {self.best_val_acc:.4f})")
            else:
                print("No best model found")
    
    def plot_training_history(self):
        """
        Plot and save training history graphs
        Creates graphs for: Loss, Accuracy, Recall, Precision, TNR
        """
        print(f"\n{'='*70}")
        print(f"📊 GENERATING TRAINING GRAPHS")
        print(f"{'='*70}\n")
        
        # Create plots directory
        plots_dir = self.checkpoint_dir / 'plots'
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        # Ensure all history arrays have the same length (trim to shortest)
        min_length = min(
            len(self.history['train_loss']),
            len(self.history['train_acc']),
            len(self.history['val_loss']),
            len(self.history['val_acc']),
            len(self.history['val_recall']),
            len(self.history['val_precision'])
        )
        
        if min_length == 0:
            print("⚠️  No training history to plot (training may have been skipped)")
            return
        
        # Trim all arrays to the same length
        for key in ['train_loss', 'train_acc', 'val_loss', 'val_acc', 'val_recall', 'val_precision', 'lr']:
            if key in self.history:
                self.history[key] = self.history[key][:min_length]
        
        epochs = range(1, min_length + 1)
        
        # 1. Loss Plot
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, self.history['train_loss'], 'b-', label='Training Loss', linewidth=2)
        plt.plot(epochs, self.history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
        plt.title(f'{self.model_name.upper()} - Training & Validation Loss', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.xlim(left=0)
        plt.ylim(bottom=0)
        from matplotlib.ticker import MultipleLocator
        ax = plt.gca()
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
        plt.tight_layout()
        plt.savefig(plots_dir / 'loss_plot.png', dpi=150)
        plt.close()
        print(f"✓ Saved: {plots_dir / 'loss_plot.png'}")
        
        # 2. Accuracy Plot
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, self.history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
        plt.plot(epochs, self.history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
        plt.title(f'{self.model_name.upper()} - Training & Validation Accuracy', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.xlim(left=0)
        plt.ylim([0, 1])
        from matplotlib.ticker import MultipleLocator
        ax = plt.gca()
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
        plt.tight_layout()
        plt.savefig(plots_dir / 'accuracy_plot.png', dpi=150)
        plt.close()
        print(f"✓ Saved: {plots_dir / 'accuracy_plot.png'}")
        
        # 3. Medical Metrics Plot (Recall & Precision)
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, self.history['val_recall'], 'g-', label='Recall (Sensitivity)', linewidth=2, marker='o', markersize=3)
        plt.plot(epochs, self.history['val_precision'], 'orange', label='Precision', linewidth=2, marker='s', markersize=3)
        plt.title(f'{self.model_name.upper()} - Medical AI Metrics', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.xlim(left=0)
        plt.ylim([0, 1])
        from matplotlib.ticker import MultipleLocator
        ax = plt.gca()
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
        plt.tight_layout()
        plt.savefig(plots_dir / 'medical_metrics_plot.png', dpi=150)
        plt.close()
        print(f"✓ Saved: {plots_dir / 'medical_metrics_plot.png'}")
        
        # 4. Combined Metrics Plot
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Loss
        axes[0, 0].plot(epochs, self.history['train_loss'], 'b-', label='Train', linewidth=2)
        axes[0, 0].plot(epochs, self.history['val_loss'], 'r-', label='Val', linewidth=2)
        axes[0, 0].set_title('Loss', fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_xlim(left=0)
        axes[0, 0].set_ylim(bottom=0)
        from matplotlib.ticker import MultipleLocator
        axes[0, 0].xaxis.set_major_locator(MultipleLocator(1))
        axes[0, 0].yaxis.set_major_locator(MultipleLocator(0.1))
        
        # Accuracy
        axes[0, 1].plot(epochs, self.history['train_acc'], 'b-', label='Train', linewidth=2)
        axes[0, 1].plot(epochs, self.history['val_acc'], 'r-', label='Val', linewidth=2)
        axes[0, 1].set_title('Accuracy', fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_xlim(left=0)
        axes[0, 1].set_ylim([0, 1])
        from matplotlib.ticker import MultipleLocator
        axes[0, 1].xaxis.set_major_locator(MultipleLocator(1))
        axes[0, 1].yaxis.set_major_locator(MultipleLocator(0.1))
        
        # Recall & Precision
        axes[1, 0].plot(epochs, self.history['val_recall'], 'g-', label='Recall', linewidth=2)
        axes[1, 0].plot(epochs, self.history['val_precision'], 'orange', label='Precision', linewidth=2)
        axes[1, 0].set_title('Recall & Precision', fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_xlim(left=0)
        axes[1, 0].set_ylim([0, 1])
        from matplotlib.ticker import MultipleLocator
        axes[1, 0].xaxis.set_major_locator(MultipleLocator(1))
        axes[1, 0].yaxis.set_major_locator(MultipleLocator(0.1))
        
        # Learning Rate
        axes[1, 1].plot(epochs, self.history['lr'], 'purple', linewidth=2)
        axes[1, 1].set_title('Learning Rate', fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('LR')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].set_xlim(left=0)
        axes[1, 1].set_yscale('log')
        from matplotlib.ticker import MultipleLocator
        axes[1, 1].xaxis.set_major_locator(MultipleLocator(1))
        
        plt.suptitle(f'{self.model_name.upper()} - Training Summary', fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(plots_dir / 'training_summary.png', dpi=150)
        plt.close()
        print(f"✓ Saved: {plots_dir / 'training_summary.png'}")
        
        print(f"\n✅ All training graphs saved to: {plots_dir}\n")
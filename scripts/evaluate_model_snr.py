#!/usr/bin/env python3
"""
SNR Model Evaluator for Radar Signal Classification
Evaluates trained model performance across different SNR levels
"""

import os
import sys
import numpy as np
import pandas as pd
import json
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from data_loader import DataLoader

def setup_logging():
    """Set up logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

class SNREvaluator:
    """
    Evaluates model performance across different SNR levels
    """
    
    def __init__(self, model_path, dataset_path, output_dir):
        """
        Initialize SNR evaluator
        
        Args:
            model_path (str): Path to trained Keras model
            dataset_path (str): Path to HDF5 dataset
            output_dir (str): Output directory for results
        """
        self.model_path = model_path
        self.dataset_path = dataset_path
        self.output_dir = output_dir
        
        # Setup logging
        self.logger = logging.getLogger('snr_evaluator')
        
        # Initialize components
        self.model = None
        self.data_loader = None
        self.label_encoder = LabelEncoder()
        
        # SNR levels to evaluate
        self.snr_levels = [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18]
        
        # Results storage
        self.results = {
            'snr_levels': [],
            'accuracies': [],
            'losses': [],
            'precisions': [],
            'recalls': [],
            'f1_scores': [],
            'am_precisions': [],
            'am_recalls': [],
            'am_f1_scores': [],
            'sample_counts': [],
            'class_distributions': []
        }
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        self._load_model()
        self._initialize_data_loader()
    
    def _load_model(self):
        """Load the trained Keras model"""
        try:
            self.logger.info(f"Loading model from {self.model_path}")
            self.model = keras.models.load_model(self.model_path)
            self.logger.info("Model loaded successfully")
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            raise
    
    def _initialize_data_loader(self):
        """Initialize data loader"""
        try:
            self.logger.info("Initializing data loader")
            self.data_loader = DataLoader(
                train_dataset_path=self.dataset_path,
                samples_per_class=50,  # Reduced for SNR analysis
                combine_am=True,
                random_state=42
            )
            self.logger.info("Data loader initialized")
        except Exception as e:
            self.logger.error(f"Error initializing data loader: {e}")
            raise
    
    def evaluate_snr_level(self, snr_level, max_samples_per_class=50):
        """
        Evaluate model performance for a specific SNR level
        
        Args:
            snr_level (float): SNR level in dB
            max_samples_per_class (int): Maximum samples per class
            
        Returns:
            dict: Evaluation results for this SNR level
        """
        self.logger.info(f"Evaluating SNR level: {snr_level} dB")
        
        try:
            # Load data for this SNR level
            X, y = self.data_loader.load_data_by_snr(snr_level, max_samples_per_class)
            
            if len(X) == 0:
                self.logger.warning(f"No samples found for SNR {snr_level} dB")
                return None
            
            # Encode labels
            if not hasattr(self.label_encoder, 'classes_'):
                self.label_encoder.fit(y)
            
            y_encoded = self.label_encoder.transform(y)
            
            # Evaluate model
            loss, accuracy = self.model.evaluate(X, y_encoded, verbose=0)
            
            # Get predictions
            predictions = self.model.predict(X, verbose=0)
            y_pred = np.argmax(predictions, axis=1)
            
            # Calculate metrics
            precision, recall, f1_score, _ = precision_recall_fscore_support(
                y_encoded, y_pred, average='weighted', zero_division=0
            )
            
            # Calculate AM-specific metrics
            am_metrics = self._calculate_am_metrics(y, y_pred)
            
            # Get class distribution
            unique, counts = np.unique(y, return_counts=True)
            class_distribution = dict(zip(unique, counts))
            
            results = {
                'snr_level': snr_level,
                'accuracy': accuracy,
                'loss': loss,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'am_precision': am_metrics['precision'],
                'am_recall': am_metrics['recall'],
                'am_f1_score': am_metrics['f1_score'],
                'sample_count': len(X),
                'class_distribution': class_distribution
            }
            
            self.logger.info(f"SNR {snr_level} dB - Accuracy: {accuracy:.4f}, "
                           f"Samples: {len(X)}, AM Precision: {am_metrics['precision']:.4f}")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error evaluating SNR {snr_level}: {e}")
            return None
    
    def _calculate_am_metrics(self, y_true, y_pred):
        """
        Calculate metrics specifically for AM signals
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            dict: AM-specific metrics
        """
        try:
            # Find AM class index
            am_class_name = 'AM_combined'
            if am_class_name in self.label_encoder.classes_:
                am_class_idx = np.where(self.label_encoder.classes_ == am_class_name)[0][0]
                
                # Create binary labels for AM vs non-AM
                y_true_binary = (y_true == am_class_idx).astype(int)
                y_pred_binary = (y_pred == am_class_idx).astype(int)
                
                # Calculate binary metrics
                precision, recall, f1_score, _ = precision_recall_fscore_support(
                    y_true_binary, y_pred_binary, average='binary', zero_division=0
                )
                
                return {
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1_score
                }
            else:
                return {'precision': 0.0, 'recall': 0.0, 'f1_score': 0.0}
                
        except Exception as e:
            self.logger.warning(f"Error calculating AM metrics: {e}")
            return {'precision': 0.0, 'recall': 0.0, 'f1_score': 0.0}
    
    def evaluate_all_snr_levels(self):
        """Evaluate model performance across all SNR levels"""
        self.logger.info("Starting evaluation across all SNR levels")
        
        for snr_level in self.snr_levels:
            results = self.evaluate_snr_level(snr_level)
            
            if results is not None:
                # Store results
                self.results['snr_levels'].append(results['snr_level'])
                self.results['accuracies'].append(results['accuracy'])
                self.results['losses'].append(results['loss'])
                self.results['precisions'].append(results['precision'])
                self.results['recalls'].append(results['recall'])
                self.results['f1_scores'].append(results['f1_score'])
                self.results['am_precisions'].append(results['am_precision'])
                self.results['am_recalls'].append(results['am_recall'])
                self.results['am_f1_scores'].append(results['am_f1_score'])
                self.results['sample_counts'].append(results['sample_count'])
                self.results['class_distributions'].append(results['class_distribution'])
        
        self.logger.info("Evaluation completed")
        self._save_results()
        self._create_visualizations()
        self._generate_latex_table()
    
    def _save_results(self):
        """Save evaluation results"""
        # Save as CSV
        df = pd.DataFrame({
            'SNR_dB': self.results['snr_levels'],
            'Accuracy': self.results['accuracies'],
            'Loss': self.results['losses'],
            'Precision': self.results['precisions'],
            'Recall': self.results['recalls'],
            'F1_Score': self.results['f1_scores'],
            'AM_Precision': self.results['am_precisions'],
            'AM_Recall': self.results['am_recalls'],
            'AM_F1_Score': self.results['am_f1_scores'],
            'Sample_Count': self.results['sample_counts']
        })
        
        csv_path = os.path.join(self.output_dir, 'snr_performance.csv')
        df.to_csv(csv_path, index=False)
        self.logger.info(f"Results saved to {csv_path}")
        
        # Save as JSON
        json_path = os.path.join(self.output_dir, 'snr_performance.json')
        
        # Convert numpy types to native Python types for JSON serialization
        def convert_numpy_types(obj):
            if hasattr(obj, 'item'):  # numpy scalar
                return obj.item()
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            elif isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            else:
                return obj
        
        json_results = convert_numpy_types(self.results)
        
        with open(json_path, 'w') as f:
            json.dump(json_results, f, indent=2)
        self.logger.info(f"Results saved to {json_path}")
    
    def _create_visualizations(self):
        """Create visualizations for SNR analysis"""
        self.logger.info("Creating visualizations")
        
        # 1. SNR vs Accuracy
        plt.figure(figsize=(12, 8))
        
        # Main accuracy plot
        plt.subplot(2, 2, 1)
        plt.plot(self.results['snr_levels'], self.results['accuracies'], 
                'o-', linewidth=2, markersize=8, color='blue', label='Overall Accuracy')
        plt.xlabel('SNR (dB)')
        plt.ylabel('Accuracy')
        plt.title('Model Accuracy vs SNR')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # AM-specific metrics
        plt.subplot(2, 2, 2)
        plt.plot(self.results['snr_levels'], self.results['am_precisions'], 
                'o-', linewidth=2, markersize=8, color='red', label='AM Precision')
        plt.plot(self.results['snr_levels'], self.results['am_recalls'], 
                's-', linewidth=2, markersize=8, color='green', label='AM Recall')
        plt.plot(self.results['snr_levels'], self.results['am_f1_scores'], 
                '^-', linewidth=2, markersize=8, color='orange', label='AM F1-Score')
        plt.xlabel('SNR (dB)')
        plt.ylabel('Score')
        plt.title('AM Signal Performance vs SNR')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # Loss plot
        plt.subplot(2, 2, 3)
        plt.plot(self.results['snr_levels'], self.results['losses'], 
                'o-', linewidth=2, markersize=8, color='purple', label='Loss')
        plt.xlabel('SNR (dB)')
        plt.ylabel('Loss')
        plt.title('Model Loss vs SNR')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # Sample count
        plt.subplot(2, 2, 4)
        plt.bar(self.results['snr_levels'], self.results['sample_counts'], 
               alpha=0.7, color='skyblue')
        plt.xlabel('SNR (dB)')
        plt.ylabel('Number of Samples')
        plt.title('Sample Count vs SNR')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'snr_vs_accuracy.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Visualizations saved to {self.output_dir}")
    
    def _generate_latex_table(self):
        """Generate LaTeX table for paper"""
        self.logger.info("Generating LaTeX table")
        
        latex_content = []
        latex_content.append("\\begin{table}[htbp]")
        latex_content.append("\\centering")
        latex_content.append("\\caption{Model Performance Across Different SNR Levels}")
        latex_content.append("\\label{tab:snr_performance}")
        latex_content.append("\\begin{tabular}{cccccc}")
        latex_content.append("\\hline")
        latex_content.append("SNR (dB) & Accuracy & Precision & Recall & F1-Score & AM Precision \\\\")
        latex_content.append("\\hline")
        
        for i, snr in enumerate(self.results['snr_levels']):
            acc = self.results['accuracies'][i]
            prec = self.results['precisions'][i]
            rec = self.results['recalls'][i]
            f1 = self.results['f1_scores'][i]
            am_prec = self.results['am_precisions'][i]
            
            latex_content.append(f"{snr:3d} & {acc:.3f} & {prec:.3f} & {rec:.3f} & {f1:.3f} & {am_prec:.3f} \\\\")
        
        latex_content.append("\\hline")
        latex_content.append("\\end{tabular}")
        latex_content.append("\\end{table}")
        
        latex_path = os.path.join(self.output_dir, 'latex_table.txt')
        with open(latex_path, 'w') as f:
            f.write('\n'.join(latex_content))
        
        self.logger.info(f"LaTeX table saved to {latex_path}")

def main():
    """Main function"""
    setup_logging()
    logger = logging.getLogger('main')
    
    # Configuration
    model_path = "results/models/best_model.h5"
    dataset_path = "/Users/felixsuarez/Downloads/RadComOta2.45GHz.hdf5"
    output_dir = "results/snr_analysis"
    
    logger.info("Starting SNR model evaluation")
    
    try:
        # Initialize evaluator
        evaluator = SNREvaluator(model_path, dataset_path, output_dir)
        
        # Run evaluation
        evaluator.evaluate_all_snr_levels()
        
        logger.info("SNR evaluation completed successfully!")
        
        # Print summary
        print("\n" + "="*60)
        print("SNR EVALUATION SUMMARY")
        print("="*60)
        
        # Find best and worst SNR levels
        best_idx = np.argmax(evaluator.results['accuracies'])
        worst_idx = np.argmin(evaluator.results['accuracies'])
        
        print(f"Best SNR: {evaluator.results['snr_levels'][best_idx]} dB "
              f"(Accuracy: {evaluator.results['accuracies'][best_idx]:.4f})")
        print(f"Worst SNR: {evaluator.results['snr_levels'][worst_idx]} dB "
              f"(Accuracy: {evaluator.results['accuracies'][worst_idx]:.4f})")
        
        print(f"\nAverage Accuracy: {np.mean(evaluator.results['accuracies']):.4f}")
        print(f"Average AM Precision: {np.mean(evaluator.results['am_precisions']):.4f}")
        
        print("="*60)
        
    except Exception as e:
        logger.error(f"Error in SNR evaluation: {e}")
        raise

if __name__ == "__main__":
    main() 
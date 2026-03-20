#!/usr/bin/env python3
"""
SNR Structure Analysis for Radar Signal Classification Dataset
Analyzes the SNR structure encoded in HDF5 keys without loading full signals
"""

import h5py
import numpy as np
import ast
import logging
import os
import json
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import seaborn as sns

def setup_logging():
    """Set up logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    # Reduce warning spam
    logging.getLogger('snr_analysis').setLevel(logging.ERROR)

def analyze_snr_structure(dataset_path):
    """
    Analyze SNR structure from HDF5 dataset keys
    
    Args:
        dataset_path (str): Path to HDF5 dataset
        
    Returns:
        dict: Analysis results
    """
    logger = logging.getLogger('snr_analysis')
    logger.info(f"Analyzing SNR structure in {dataset_path}")
    
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    
    # Initialize analysis containers
    snr_mapping = {}
    snr_distribution = defaultdict(int)
    modulation_snr_distribution = defaultdict(lambda: defaultdict(int))
    signal_type_snr_distribution = defaultdict(lambda: defaultdict(int))
    
    try:
        with h5py.File(dataset_path, 'r') as f:
            # Get all keys
            all_keys = list(f.keys())
            logger.info(f"Total keys in dataset: {len(all_keys)}")
            
            # Analyze each key
            for key in all_keys:
                try:
                    # Parse key as tuple
                    if isinstance(key, str) and '(' in key:
                        key_tuple = ast.literal_eval(key)
                    else:
                        key_tuple = key
                    
                    # Extract components
                    modulation = key_tuple[0]
                    signal_type = key_tuple[1]
                    param1 = key_tuple[2]
                    snr_index = int(key_tuple[3])  # Convert to int
                    
                    # Calculate SNR value
                    snr_dB = -20 + (snr_index % 41)  # Range: -20 to 20 dB
                    
                    # Store mappings
                    snr_mapping[snr_index] = snr_dB
                    snr_distribution[snr_dB] += 1
                    modulation_snr_distribution[modulation][snr_dB] += 1
                    signal_type_snr_distribution[signal_type][snr_dB] += 1
                    
                except Exception as e:
                    # Only log first few errors to avoid spam
                    if len([k for k in all_keys[:100] if k == key]) <= 3:
                        logger.warning(f"Could not parse key {key}: {e}")
                    continue
            
            # Analysis results
            results = {
                'total_keys': len(all_keys),
                'snr_mapping': dict(snr_mapping),
                'snr_distribution': dict(snr_distribution),
                'modulation_snr_distribution': dict(modulation_snr_distribution),
                'signal_type_snr_distribution': dict(signal_type_snr_distribution),
                'unique_snr_levels': sorted(set(snr_mapping.values())),
                'unique_modulations': list(set(k[0] for k in [ast.literal_eval(k) if isinstance(k, str) else k for k in all_keys if isinstance(k, str) and '(' in k or isinstance(k, tuple)])),
                'unique_signal_types': list(set(k[1] for k in [ast.literal_eval(k) if isinstance(k, str) else k for k in all_keys if isinstance(k, str) and '(' in k or isinstance(k, tuple)]))
            }
            
            logger.info(f"Analysis completed successfully")
            logger.info(f"Unique SNR levels: {len(results['unique_snr_levels'])}")
            if results['unique_snr_levels']:
                logger.info(f"SNR range: {min(results['unique_snr_levels'])} to {max(results['unique_snr_levels'])} dB")
            
            return results
            
    except Exception as e:
        logger.error(f"Error analyzing dataset: {e}")
        raise

def create_snr_visualizations(results, output_dir):
    """
    Create visualizations for SNR analysis
    
    Args:
        results (dict): Analysis results
        output_dir (str): Output directory for plots
    """
    logger = logging.getLogger('snr_analysis')
    logger.info("Creating SNR visualizations")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. SNR Distribution
    plt.figure(figsize=(12, 6))
    snr_levels = sorted(results['snr_distribution'].keys())
    snr_counts = [results['snr_distribution'][snr] for snr in snr_levels]
    
    plt.bar(snr_levels, snr_counts, alpha=0.7, color='skyblue')
    plt.xlabel('SNR (dB)')
    plt.ylabel('Number of Samples')
    plt.title('SNR Distribution in Dataset')
    plt.grid(True, alpha=0.3)
    plt.xticks(snr_levels[::2])  # Show every other tick
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'snr_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. SNR by Modulation
    plt.figure(figsize=(15, 8))
    modulations = list(results['modulation_snr_distribution'].keys())
    snr_levels = sorted(results['unique_snr_levels'])
    
    # Create heatmap data
    heatmap_data = []
    for modulation in modulations:
        row = []
        for snr in snr_levels:
            row.append(results['modulation_snr_distribution'][modulation].get(snr, 0))
        heatmap_data.append(row)
    
    sns.heatmap(heatmap_data, 
                xticklabels=snr_levels[::2],  # Show every other tick
                yticklabels=modulations,
                cmap='YlOrRd',
                annot=False,
                cbar_kws={'label': 'Number of Samples'})
    plt.xlabel('SNR (dB)')
    plt.ylabel('Modulation Type')
    plt.title('SNR Distribution by Modulation Type')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'snr_by_modulation.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Visualizations saved to {output_dir}")

def generate_snr_summary(results, output_dir):
    """
    Generate detailed SNR summary report
    
    Args:
        results (dict): Analysis results
        output_dir (str): Output directory
    """
    logger = logging.getLogger('snr_analysis')
    logger.info("Generating SNR summary report")
    
    os.makedirs(output_dir, exist_ok=True)
    
    with open(os.path.join(output_dir, 'snr_summary.txt'), 'w') as f:
        f.write("SNR STRUCTURE ANALYSIS REPORT\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Dataset Analysis:\n")
        f.write(f"- Total keys: {results['total_keys']:,}\n")
        f.write(f"- Unique SNR levels: {len(results['unique_snr_levels'])}\n")
        if results['unique_snr_levels']:
            f.write(f"- SNR range: {min(results['unique_snr_levels'])} to {max(results['unique_snr_levels'])} dB\n")
        f.write(f"- Unique modulations: {len(results['unique_modulations'])}\n")
        f.write(f"- Unique signal types: {len(results['unique_signal_types'])}\n\n")
        
        f.write("SNR Mapping (Index -> dB):\n")
        for snr_index, snr_dB in sorted(results['snr_mapping'].items()):
            f.write(f"  {snr_index:2d} -> {snr_dB:3d} dB\n")
        f.write("\n")
        
        f.write("SNR Distribution:\n")
        for snr_dB in sorted(results['snr_distribution'].keys()):
            count = results['snr_distribution'][snr_dB]
            percentage = (count / results['total_keys']) * 100
            f.write(f"  {snr_dB:3d} dB: {count:6d} samples ({percentage:5.1f}%)\n")
        f.write("\n")
        
        f.write("Modulation Types:\n")
        for modulation in sorted(results['unique_modulations']):
            f.write(f"  - {modulation}\n")
        f.write("\n")
        
        f.write("Signal Types:\n")
        for signal_type in sorted(results['unique_signal_types']):
            f.write(f"  - {signal_type}\n")
        f.write("\n")
        
        # Find SNR levels with most samples
        sorted_snr = sorted(results['snr_distribution'].items(), key=lambda x: x[1], reverse=True)
        f.write("Top 5 SNR levels by sample count:\n")
        for i, (snr_dB, count) in enumerate(sorted_snr[:5]):
            percentage = (count / results['total_keys']) * 100
            f.write(f"  {i+1}. {snr_dB:3d} dB: {count:6d} samples ({percentage:5.1f}%)\n")
    
    logger.info(f"Summary report saved to {output_dir}/snr_summary.txt")

def main():
    """Main function"""
    setup_logging()
    logger = logging.getLogger('main')
    
    # Configuration
    dataset_path = "/Users/felixsuarez/Downloads/RadComOta2.45GHz.hdf5"
    output_dir = "results/snr_analysis"
    
    logger.info("Starting SNR structure analysis")
    
    try:
        # Step 1: Analyze SNR structure
        results = analyze_snr_structure(dataset_path)
        
        # Step 2: Create visualizations
        create_snr_visualizations(results, output_dir)
        
        # Step 3: Generate summary
        generate_snr_summary(results, output_dir)
        
        # Step 4: Save results as JSON
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, 'snr_analysis_results.json'), 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info("SNR analysis completed successfully!")
        logger.info(f"Results saved to: {output_dir}")
        
        # Print key findings
        print("\n" + "="*50)
        print("KEY FINDINGS:")
        print(f"- Total samples: {results['total_keys']:,}")
        if results['unique_snr_levels']:
            print(f"- SNR range: {min(results['unique_snr_levels'])} to {max(results['unique_snr_levels'])} dB")
        print(f"- Available SNR levels: {len(results['unique_snr_levels'])}")
        print(f"- Modulations: {len(results['unique_modulations'])}")
        print("="*50)
        
    except Exception as e:
        logger.error(f"Error in SNR analysis: {e}")
        raise

if __name__ == "__main__":
    main() 
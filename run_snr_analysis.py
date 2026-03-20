#!/usr/bin/env python3
"""
SNR Analysis Pipeline for Radar Signal Classification
Automated pipeline for analyzing model performance across different SNR levels
"""

import os
import sys
import subprocess
import logging
import time
import json
from pathlib import Path

def setup_logging():
    """Set up logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

def run_command(command, description):
    """
    Run a command and handle errors
    
    Args:
        command (str): Command to run
        description (str): Description of what the command does
    """
    logger = logging.getLogger('pipeline')
    logger.info(f"Running: {description}")
    logger.info(f"Command: {command}")
    
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info(f"✅ {description} completed successfully")
            if result.stdout:
                logger.debug(f"Output: {result.stdout}")
        else:
            logger.error(f"❌ {description} failed")
            logger.error(f"Error: {result.stderr}")
            raise RuntimeError(f"Command failed: {command}")
            
    except Exception as e:
        logger.error(f"❌ Error running {description}: {e}")
        raise

def check_output_files():
    """Check that all expected output files were created"""
    logger = logging.getLogger('pipeline')
    logger.info("Checking output files")
    
    expected_files = [
        "results/snr_analysis/snr_analysis_results.json",
        "results/snr_analysis/snr_summary.txt",
        "results/snr_analysis/snr_distribution.png",
        "results/snr_analysis/snr_by_modulation.png",
        "results/snr_analysis/snr_performance.csv",
        "results/snr_analysis/snr_performance.json",
        "results/snr_analysis/snr_vs_accuracy.png",
        "results/snr_analysis/latex_table.txt"
    ]
    
    missing_files = []
    for file_path in expected_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
    
    if missing_files:
        logger.warning(f"Missing files: {missing_files}")
        return False
    else:
        logger.info("✅ All expected output files created")
        return True

def print_summary():
    """Print final summary of the analysis"""
    logger = logging.getLogger('pipeline')
    
    try:
        # Load SNR analysis results
        with open("results/snr_analysis/snr_analysis_results.json", 'r') as f:
            snr_analysis = json.load(f)
        
        # Load performance results
        with open("results/snr_analysis/snr_performance.json", 'r') as f:
            performance = json.load(f)
        
        print("\n" + "="*80)
        print("🎯 SNR ANALYSIS COMPLETED SUCCESSFULLY!")
        print("="*80)
        
        print("\n📊 DATASET ANALYSIS:")
        print(f"   • Total samples: {snr_analysis['total_keys']:,}")
        print(f"   • SNR range: {min(snr_analysis['unique_snr_levels'])} to {max(snr_analysis['unique_snr_levels'])} dB")
        print(f"   • Available SNR levels: {len(snr_analysis['unique_snr_levels'])}")
        print(f"   • Modulations: {len(snr_analysis['unique_modulations'])}")
        
        if performance['snr_levels']:
            print("\n📈 MODEL PERFORMANCE:")
            best_idx = max(range(len(performance['accuracies'])), key=lambda i: performance['accuracies'][i])
            worst_idx = min(range(len(performance['accuracies'])), key=lambda i: performance['accuracies'][i])
            
            print(f"   • Best SNR: {performance['snr_levels'][best_idx]} dB (Accuracy: {performance['accuracies'][best_idx]:.4f})")
            print(f"   • Worst SNR: {performance['snr_levels'][worst_idx]} dB (Accuracy: {performance['accuracies'][worst_idx]:.4f})")
            print(f"   • Average Accuracy: {sum(performance['accuracies'])/len(performance['accuracies']):.4f}")
            
            if performance['am_precisions']:
                avg_am_precision = sum(performance['am_precisions'])/len(performance['am_precisions'])
                print(f"   • Average AM Precision: {avg_am_precision:.4f}")
        
        print("\n📁 OUTPUT FILES:")
        output_files = [
            "results/snr_analysis/snr_analysis_results.json",
            "results/snr_analysis/snr_summary.txt", 
            "results/snr_analysis/snr_performance.csv",
            "results/snr_analysis/snr_performance.json",
            "results/snr_analysis/snr_vs_accuracy.png",
            "results/snr_analysis/latex_table.txt"
        ]
        
        for file_path in output_files:
            if os.path.exists(file_path):
                size = os.path.getsize(file_path)
                print(f"   ✅ {file_path} ({size:,} bytes)")
            else:
                print(f"   ❌ {file_path} (MISSING)")
        
        print("\n🎯 NEXT STEPS:")
        print("   1. Review snr_summary.txt for detailed analysis")
        print("   2. Check snr_vs_accuracy.png for visualizations")
        print("   3. Use latex_table.txt in your paper")
        print("   4. Analyze snr_performance.csv for detailed metrics")
        
        print("="*80)
        
    except Exception as e:
        logger.error(f"Error printing summary: {e}")

def main():
    """Main pipeline function"""
    setup_logging()
    logger = logging.getLogger('main')
    
    start_time = time.time()
    
    logger.info("🚀 Starting SNR Analysis Pipeline")
    logger.info("="*60)
    
    try:
        # Step 1: Analyze SNR structure
        logger.info("STEP 1: Analyzing SNR structure")
        run_command(
            "python scripts/snr_structure_analysis.py",
            "SNR structure analysis"
        )
        
        # Step 2: Evaluate model by SNR
        logger.info("STEP 2: Evaluating model across SNR levels")
        run_command(
            "python scripts/evaluate_model_snr.py",
            "SNR model evaluation"
        )
        
        # Step 3: Verify outputs
        logger.info("STEP 3: Verifying output files")
        if not check_output_files():
            logger.warning("Some expected files are missing")
        
        # Step 4: Print summary
        logger.info("STEP 4: Generating final summary")
        print_summary()
        
        # Calculate total time
        total_time = time.time() - start_time
        logger.info(f"✅ Pipeline completed in {total_time:.2f} seconds")
        
    except Exception as e:
        logger.error(f"❌ Pipeline failed: {e}")
        raise

if __name__ == "__main__":
    main() 
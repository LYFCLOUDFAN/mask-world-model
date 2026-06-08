"""
Visualize training loss from log files.

Usage:
    python scripts/visualize_loss.py --log_file outputs/libero_action_training/2026_01_13_09_41_27/log_rank0_20260113_094129.txt
    python scripts/visualize_loss.py --log_file outputs/libero_action_training/2026_01_13_09_41_27/log_rank0_20260113_094129.txt --smooth 100
"""

import re
import argparse
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def parse_log_file(log_file):
    """Parse log file to extract loss and learning rate."""
    steps = []
    losses = []
    lrs = []
    
    # Pattern to match: "Training steps: X/Y [time], loss=value, lr=value"
    pattern = r'Training steps:\s+\d+/\d+\s+\[.*?\]\s+loss=([\d.]+),\s+lr=([\d.e-]+)'
    
    with open(log_file, 'r') as f:
        for line in f:
            match = re.search(pattern, line)
            if match:
                loss = float(match.group(1))
                lr = float(match.group(2))
                
                # Extract step number from the line
                step_match = re.search(r'Training steps:\s+(\d+)/', line)
                if step_match:
                    step = int(step_match.group(1))
                    steps.append(step)
                    losses.append(loss)
                    lrs.append(lr)
    
    return np.array(steps), np.array(losses), np.array(lrs)


def smooth_curve(values, window_size=100):
    """Apply moving average smoothing."""
    if len(values) < window_size:
        return values
    
    smoothed = []
    for i in range(len(values)):
        start = max(0, i - window_size // 2)
        end = min(len(values), i + window_size // 2)
        smoothed.append(np.mean(values[start:end]))
    
    return np.array(smoothed)


def plot_loss(steps, losses, lrs, output_dir=None, smooth_window=0):
    """Plot loss and learning rate curves."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Plot loss
    if smooth_window > 0:
        losses_smooth = smooth_curve(losses, smooth_window)
        ax1.plot(steps, losses, alpha=0.3, color='blue', label='Raw Loss', linewidth=0.5)
        ax1.plot(steps, losses_smooth, color='blue', label=f'Smoothed Loss (window={smooth_window})', linewidth=2)
    else:
        ax1.plot(steps, losses, color='blue', label='Loss', linewidth=1)
    
    ax1.set_xlabel('Training Step')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot learning rate
    ax2.plot(steps, lrs, color='green', label='Learning Rate', linewidth=1)
    ax2.set_xlabel('Training Step')
    ax2.set_ylabel('Learning Rate')
    ax2.set_title('Learning Rate Schedule')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')
    
    plt.tight_layout()
    
    if output_dir:
        output_path = Path(output_dir) / 'loss_plot.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to: {output_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='Visualize training loss from log files')
    parser.add_argument('--log_file', type=str, required=True, help='Path to log file')
    parser.add_argument('--output_dir', type=str, default=None, help='Directory to save plot (default: same as log file)')
    parser.add_argument('--smooth', type=int, default=0, help='Smoothing window size (0 = no smoothing)')
    parser.add_argument('--show', action='store_true', help='Show plot interactively')
    
    args = parser.parse_args()
    
    log_file = Path(args.log_file)
    if not log_file.exists():
        print(f"Error: Log file not found: {log_file}")
        return
    
    print(f"Parsing log file: {log_file}")
    steps, losses, lrs = parse_log_file(log_file)
    
    if len(steps) == 0:
        print("Error: No loss data found in log file")
        return
    
    print(f"Found {len(steps)} data points")
    print(f"Step range: {steps.min()} - {steps.max()}")
    print(f"Loss range: {losses.min():.4f} - {losses.max():.4f}")
    print(f"Final loss: {losses[-1]:.4f}")
    
    output_dir = args.output_dir if args.output_dir else log_file.parent
    plot_loss(steps, losses, lrs, output_dir=output_dir, smooth_window=args.smooth)
    
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()





import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
import warnings
warnings.filterwarnings('ignore')

# Set publication-quality style
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.titlesize'] = 13

# ===========================
# Figure 1: Accuracy vs Epsilon (UPDATED - 4-subplot grid)
# ===========================

def create_accuracy_vs_epsilon_plots(results_df, save_path='figure_accuracy_vs_epsilon.png'):
    """
    Create 2x2 subplot showing accuracy vs epsilon for all algorithms.
    Updated to include all epsilon values: 0.5, 1.0, 2.0, 3.0, 5.0, 10.0
    """
    print("Creating Figure 1: Accuracy vs Epsilon plots...")

    # Filter to only base noise types (not hybrid variations)
    results_filtered = results_df[results_df['noise_type'].isin(['laplace', 'gaussian', 'hybrid(α=0.5)'])].copy()
    results_filtered['noise_type'] = results_filtered['noise_type'].replace('hybrid(α=0.5)', 'hybrid')

    models = ['K-Means', 'Logistic Regression', 'Random Forest', 'Naive Bayes']

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    colors = {'laplace': '#1f77b4', 'gaussian': '#2ca02c', 'hybrid': '#d62728'}
    markers = {'laplace': 'o', 'gaussian': 's', 'hybrid': '^'}
    linestyles = {'laplace': '-', 'gaussian': '--', 'hybrid': '-.'}

    epsilon_values = [0.5, 1.0, 2.0, 3.0, 5.0, 10.0]

    for idx, model in enumerate(models):
        ax = axes[idx]
        model_data = results_filtered[results_filtered['model'] == model]

        # Get baseline for this model
        baseline_acc = None
        try:
            baseline_df = pd.read_csv('../results/baseline_results.csv')
            baseline_vals = baseline_df[baseline_df['model'] == model]['accuracy'].values
            if len(baseline_vals) > 0:
                baseline_acc = baseline_vals[0] * 100
        except:
            pass

        for noise_type in ['laplace', 'gaussian', 'hybrid']:
            noise_data = model_data[model_data['noise_type'] == noise_type]
            if len(noise_data) > 0:
                grouped = noise_data.groupby('epsilon')['accuracy'].mean().reset_index()

                # Sort by epsilon to ensure correct line plotting
                grouped = grouped.sort_values('epsilon')

                ax.plot(grouped['epsilon'], grouped['accuracy'] * 100,
                        marker=markers[noise_type],
                        color=colors[noise_type],
                        linestyle=linestyles[noise_type],
                        linewidth=2.5,
                        markersize=9,
                        label=noise_type.capitalize(),
                        alpha=0.85)

        # Customize x-axis for better readability with wider range
        ax.set_xscale('log')
        ax.set_xticks(epsilon_values)
        ax.set_xticklabels([f'{eps}' for eps in epsilon_values])
        ax.set_xlim(0.4, 12)

        ax.set_xlabel('Privacy Budget (ε)', fontweight='bold', fontsize=11)
        ax.set_ylabel('Accuracy (%)', fontweight='bold', fontsize=11)
        ax.set_title(f'{model}', fontweight='bold', pad=12, fontsize=12)
        ax.grid(True, alpha=0.3, linestyle='--', which='both')
        ax.set_ylim(0, 100)

        # Add horizontal line at baseline
        if baseline_acc is not None:
            ax.axhline(y=baseline_acc, color='black', linestyle=':',
                       linewidth=2, alpha=0.6, label='Baseline (No DP)')

            # Add shaded region showing 90-100% of baseline
            ax.axhspan(baseline_acc * 0.9, baseline_acc, alpha=0.1, color='green',
                       label='≥90% Baseline')

        ax.legend(loc='best', framealpha=0.95, fontsize=9)

        # Add annotation for best performing configuration at ε=10
        if len(model_data) > 0:
            eps_10_data = model_data[model_data['epsilon'] == 10.0]
            if len(eps_10_data) > 0:
                best_row = eps_10_data.loc[eps_10_data['accuracy'].idxmax()]
                best_acc = best_row['accuracy'] * 100
                best_noise = best_row['noise_type']

                # Only annotate if accuracy is good (>70%)
                if best_acc > 70:
                    ax.annotate(f'{best_acc:.1f}%\n({best_noise})',
                                xy=(10, best_acc),
                                xytext=(15, best_acc),
                                fontsize=8,
                                bbox=dict(boxstyle='round,pad=0.4', facecolor='yellow', alpha=0.7),
                                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0', lw=1.5))

    plt.suptitle('Accuracy vs Privacy Budget: Input Perturbation with Differential Privacy\n(Higher ε = Weaker Privacy, Higher Utility)',
                 fontweight='bold', fontsize=13, y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved to {save_path}")
    plt.close()

# ===========================
# Figure 2: Privacy Improvement over Baseline
# ===========================

def create_privacy_improvement_plot(attack_df, save_path='figure_privacy_improvement.png'):
    """
    Show how DP improves privacy compared to baseline (no DP).
    Only shows Attribute Inference and Data Reconstruction attacks.
    X-axis order: No DP, 10.0, 5.0, 3.0, 2.0, 1.0, 0.5
    """
    print("Creating Figure 2: Privacy Improvement over Baseline...")

    baseline_attacks = attack_df[attack_df['epsilon'] == 'baseline']
    dp_attacks = attack_df[attack_df['epsilon'] != 'baseline'].copy()
    dp_attacks['epsilon'] = pd.to_numeric(dp_attacks['epsilon'])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Only Attribute Inference and Reconstruction
    attack_metrics = [
        ('attribute_inference_accuracy', 'Attribute Inference Attack', 'Success Rate (%)'),
        ('reconstruction_correlation', 'Data Reconstruction Attack', 'Correlation')
    ]

    # Reverse order: 10.0, 5.0, 3.0, 2.0, 1.0, 0.5
    epsilon_values = sorted(dp_attacks['epsilon'].unique(), reverse=True)

    for idx, (metric, title, ylabel) in enumerate(attack_metrics):
        ax = axes[idx]

        baseline_avg = baseline_attacks[metric].mean()

        dp_averages = []
        for eps in epsilon_values:
            eps_data = dp_attacks[dp_attacks['epsilon'] == eps]
            dp_avg = eps_data[metric].mean()
            dp_averages.append(dp_avg)

        if 'accuracy' in metric:
            baseline_avg *= 100
            dp_averages = [x * 100 for x in dp_averages]

        # X-axis order: No DP, 10.0, 5.0, 3.0, 2.0, 1.0, 0.5
        x_positions = [0] + list(range(1, len(epsilon_values) + 1))
        values = [baseline_avg] + dp_averages
        labels = ['No DP\n(Baseline)'] + [f'ε={eps}' for eps in epsilon_values]

        bars = ax.bar(x_positions, values, color=['#e74c3c'] + ['#3498db'] * len(epsilon_values),
                      alpha=0.7, edgecolor='black', linewidth=1.5)

        if 'accuracy' in metric:
            # Attribute Inference Attack
            ax.axhline(y=50, color='green', linestyle='--', linewidth=2,
                       label='Ideal (Random = 50%)', alpha=0.7)
            ax.set_ylim(0, 100)

            # Add value labels
            for i, (bar, val) in enumerate(zip(bars, values)):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 2,
                        f'{val:.1f}%',
                        ha='center', va='bottom', fontsize=10, fontweight='bold')

                # Improvement percentage
                if i > 0:
                    improvement = ((baseline_avg - val) / baseline_avg) * 100
                    color = 'green' if improvement > 0 else 'red'
                    ax.text(bar.get_x() + bar.get_width()/2., height * 0.5,
                            f'{improvement:+.1f}%',
                            ha='center', va='center', fontsize=9,
                            color=color, fontweight='bold',
                            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9,
                                      edgecolor=color, linewidth=2))

        else:
            # Data Reconstruction Attack - FIXED FORMATTING
            ax.axhline(y=0, color='green', linestyle='--', linewidth=2,
                       label='Ideal (No Correlation = 0)', alpha=0.7)

            # Calculate appropriate y-limit
            max_dp_value = max(dp_averages) if dp_averages else 0.5

            # If baseline is much higher than DP values, use dual visualization
            if baseline_avg > 0.8 and max_dp_value < 0.4:
                # Create a break in the axis using two different y-ranges
                # Main range: 0 to slightly above max DP value
                y_max_main = max_dp_value * 1.3
                ax.set_ylim(0, y_max_main)

                # Draw all DP bars normally
                for i in range(1, len(bars)):
                    bar = bars[i]
                    val = values[i]
                    height = bar.get_height()

                    # Value label on top
                    ax.text(bar.get_x() + bar.get_width()/2., height + y_max_main * 0.02,
                            f'{val:.3f}',
                            ha='center', va='bottom', fontsize=10, fontweight='bold')

                    # Improvement percentage
                    improvement = ((baseline_avg - val) / (baseline_avg + 1e-10)) * 100
                    color = 'green' if improvement > 0 else 'red'
                    ax.text(bar.get_x() + bar.get_width()/2., height * 0.5,
                            f'{improvement:+.1f}%',
                            ha='center', va='center', fontsize=9,
                            color=color, fontweight='bold',
                            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9,
                                      edgecolor=color, linewidth=2))

                # For baseline bar, clip it and add annotation
                baseline_bar = bars[0]
                baseline_bar.set_height(y_max_main)  # Cap the bar
                baseline_bar.set_color('#e74c3c')
                baseline_bar.set_hatch('///')  # Add pattern to show it's clipped

                # Add text at top of clipped bar
                ax.text(baseline_bar.get_x() + baseline_bar.get_width()/2., y_max_main * 0.95,
                        f'Baseline\n{baseline_avg:.2f}',
                        ha='center', va='top', fontsize=10, fontweight='bold',
                        color='white',
                        bbox=dict(boxstyle='round', facecolor='#e74c3c', alpha=0.9,
                                  edgecolor='black', linewidth=2))

                # Add break indicator (zigzag lines)
                d = 0.015  # size of break mark
                kwargs = dict(transform=ax.transAxes, color='k', clip_on=False, linewidth=1.5)
                # Draw zigzag on baseline bar
                ax.plot((0.11, 0.13), (0.97, 0.99), **kwargs)
                ax.plot((0.13, 0.15), (0.99, 0.97), **kwargs)

            else:
                # Normal case: all values fit comfortably
                ax.set_ylim(0, max(values) * 1.15)

                for i, (bar, val) in enumerate(zip(bars, values)):
                    height = bar.get_height()

                    # Value label
                    ax.text(bar.get_x() + bar.get_width()/2., height + max(values) * 0.02,
                            f'{val:.3f}',
                            ha='center', va='bottom', fontsize=10, fontweight='bold')

                    # Improvement percentage for DP bars
                    if i > 0:
                        improvement = ((baseline_avg - val) / (baseline_avg + 1e-10)) * 100
                        color = 'green' if improvement > 0 else 'red'
                        ax.text(bar.get_x() + bar.get_width()/2., height * 0.5,
                                f'{improvement:+.1f}%',
                                ha='center', va='center', fontsize=9,
                                color=color, fontweight='bold',
                                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9,
                                          edgecolor=color, linewidth=2))

        ax.set_xticks(x_positions)
        ax.set_xticklabels(labels, fontsize=10, fontweight='bold')
        ax.set_ylabel(ylabel, fontweight='bold', fontsize=12)
        ax.set_title(title, fontweight='bold', fontsize=13, pad=10)
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(loc='best', fontsize=10, framealpha=0.9)

    plt.suptitle('Privacy Protection: Baseline (No DP) vs Differential Privacy\n(Lower values = Better privacy protection)',
                 fontweight='bold', fontsize=15, y=0.98)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved to {save_path}")
    plt.close()

# ===========================
# Main Function
# ===========================

def generate_all_figures():
    """Generate required figures for the paper."""

    print("="*80)
    print("GENERATING FIGURES FOR PAPER")
    print("="*80 + "\n")

    print("Loading experimental results...")
    try:
        results_df = pd.read_csv('../results/dp_experiments_results.csv')
        attack_df = pd.read_csv('../results/privacy_attack_results.csv')
        baseline_df = pd.read_csv('../results/baseline_results.csv')
        print(f"  Loaded {len(results_df)} experimental results")
        print(f"  Loaded {len(attack_df)} attack results")
        print(f"  Loaded {len(baseline_df)} baseline results\n")
    except FileNotFoundError as e:
        print(f"Error: Could not find results files. Please run experiments first.")
        print(f"Missing file: {e}")
        return

    # Generate only the required figures
    create_accuracy_vs_epsilon_plots(results_df)
    create_privacy_improvement_plot(attack_df)

    print("\n" + "="*80)
    print("ALL FIGURES GENERATED SUCCESSFULLY")
    print("="*80)
    print("\nGenerated figures:")
    print("  1. figure_accuracy_vs_epsilon.png - Main accuracy results (4 subplots)")
    print("  2. figure_privacy_improvement.png - Privacy protection analysis (2 subplots)")
    print("\nNote: These figures are publication-ready at 300 DPI")

if __name__ == "__main__":
    generate_all_figures()
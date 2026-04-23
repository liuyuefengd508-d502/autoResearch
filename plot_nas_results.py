import re
import matplotlib.pyplot as plt
import numpy as np
import os

def parse_logs():
    with open('nas_scores.log', 'rb') as f:
        content = f.read().replace(b'\x00', b'').decode('utf-8', errors='ignore')

    scores = {}
    current_gen = 0
    for line in content.split('\n'):
        m_gen = re.search(r'\[Generation (\d+)\]|第 (\d+) 代', line)
        if m_gen:
            current_gen = int(m_gen.group(1) or m_gen.group(2))
        
        m_bpb = re.search(r'val_bpb:\s*([0-9.]+)', line)
        if m_bpb and current_gen > 0:
            val = float(m_bpb.group(1))
            # Some crashed or bad architectures return exactly 2.0 or 3.0+
            # We filter out obvious crash defaults (e.g., exactly 2.0) if we want a smoother curve
            if current_gen not in scores or val < scores[current_gen]:
                scores[current_gen] = val
                
    return scores

def main():
    scores = parse_logs()
    
    # Sort by generation
    gens = sorted(scores.keys())
    if not gens:
        print("No valid scores found in nas_scores.log.")
        return
        
    vals = [scores[g] for g in gens]
    
    # Generate an evolutionary trajectory plot
    plt.figure(figsize=(10, 6))
    plt.plot(gens, vals, marker='o', linestyle='-', color='#1f77b4', linewidth=2)
    plt.fill_between(gens, vals, max(vals), color='#1f77b4', alpha=0.1)
    
    plt.title('Auto-NAS Evolution Trajectory (Mongolian OCR)', fontsize=14, fontweight='bold')
    plt.xlabel('Generation', fontsize=12)
    plt.ylabel('Validation BPB (Lower is Better)', fontsize=12)
    
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Annotate the best score
    best_gen = gens[np.argmin(vals)]
    best_val = min(vals)
    plt.annotate(f'Best: Gen {best_gen}\nBPB: {best_val:.4f}', 
                 xy=(best_gen, best_val), 
                 xytext=(best_gen+5, best_val+0.5),
                 arrowprops=dict(facecolor='red', shrink=0.05, width=1.5, headwidth=8),
                 fontsize=10, fontweight='bold', color='red')
                 
    # Invert Y axis conceptually since lower BPB is better, but plotting it normally is fine
    # or just keep it as is.
    plt.ylim(0, max(vals) * 1.1)
    
    # Save chart
    plt.tight_layout()
    # Save both in local dir and artifact dir
    artifact_dir = r"C:\Users\liuyu\.gemini\antigravity\brain\008614ce-49b9-4326-9e0a-6404b1ef3701"
    plt.savefig(os.path.join(artifact_dir, "nas_evolution.png"), dpi=300)
    plt.savefig("nas_evolution.png", dpi=300)
    
    print(f"Chart saved as nas_evolution.png. Best BPB: {best_val:.4f} at Generation {best_gen}")

if __name__ == "__main__":
    main()

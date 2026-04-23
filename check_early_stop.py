import os
import sys

def main():
    if not os.path.exists("nas_scores.log"):
        sys.exit(0)
        
    try:
        # Read file correctly handling the PowerShell UTF-8/16 encoding
        with open("nas_scores.log", "rb") as f:
            raw_bytes = f.read()
        log_text = raw_bytes.decode("utf-8", errors="ignore").replace("\x00", "")
        
        # Extract all val_bpb scores
        scores = []
        for line in log_text.split('\n'):
            if "val_bpb:" in line:
                try:
                    score = float(line.split("val_bpb:")[1].strip())
                    scores.append(score)
                except:
                    pass
                    
        PATIENCE = 20
        if len(scores) < PATIENCE:
            sys.exit(0)
            
        best_score = min(scores)
        best_idx = scores.index(best_score)
        
        # If the best score happened more than PATIENCE generations ago
        generations_since_best = len(scores) - 1 - best_idx
        
        if generations_since_best >= PATIENCE:
            print(f"\n[================ EARLY STOPPING ================]")
            print(f" 自动判定：连续 {generations_since_best} 代未能打破历史最佳记录！")
            print(f" 历史最佳记录: val_bpb = {best_score:.6f} (产生于第 {best_idx + 1} 次成功训练)")
            print(f" 演化潜力已榨干，触发早停机制。")
            print(f"[================================================]")
            sys.exit(2) # Magic exit code for early stop
            
    except Exception as e:
        print(f"Early stop check failed: {e}")
        
    sys.exit(0)

if __name__ == "__main__":
    main()

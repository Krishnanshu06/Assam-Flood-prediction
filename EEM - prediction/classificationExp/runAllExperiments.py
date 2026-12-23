import os
import subprocess
import pandas as pd

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    scripts = [
        "knnClassification.py",
        "decisionTreeClassification.py",
        "randomForestClassification.py",
        "svmClassification.py",
        "neuralNetworkClassification.py"
    ]
    
    print("=" * 70)
    print("Running All Classification Experiments on Engineered Dataset...")
    print("=" * 70)
    
    for script in scripts:
        script_path = os.path.join(script_dir, script)
        print(f"\n>>> Running {script}...")
        result = subprocess.run(["python", script_path], cwd=script_dir, capture_output=True, text=True)
        if result.returncode == 0:
            print(result.stdout)
        else:
            print(f"Error running {script}:\n{result.stderr}")
            
    print("\nAll experiments finished. Results logged to experiment_results.txt.")

if __name__ == "__main__":
    main()

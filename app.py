
# Flask dashboard backend for LLM-Driven Federated
# Feature Engineering.


import json
import os
import threading
import subprocess
import sys
from flask import Flask, jsonify, send_from_directory

app = Flask(__name__, static_folder='dashboard')

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

experiment_status = {'running': False, 'log': []}
experiment_lock   = threading.Lock()


def read_json(filename):
    path = os.path.join(RESULTS_DIR, filename)
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return None


@app.route('/')
def index():
    return send_from_directory('dashboard', 'index.html')


@app.route('/api/status')
def status():
    with experiment_lock:
        return jsonify(experiment_status)


@app.route('/api/results')
def results():
    baseline = read_json('baseline_metrics.json')   # list of {accuracy, f1, auc}
    enhanced = read_json('enhanced_metrics.json')   # list of {accuracy, f1, auc}
    selected = read_json('selected_features.json')  # list of feature dicts

    # Also try to read scored features from feature_selector output
    scored   = read_json('scored_features.json')    # optional richer format

    return jsonify({
        'baseline':         baseline,
        'enhanced':         enhanced,
        'selected_features': scored or selected,
        'has_results':      baseline is not None and enhanced is not None
    })


@app.route('/api/run', methods=['POST'])
def run_experiment():
    with experiment_lock:
        if experiment_status['running']:
            return jsonify({'error': 'Experiment already running'}), 400
        experiment_status['running'] = True
        experiment_status['log']     = []

    def run():
        try:
            process = subprocess.Popen(
                [sys.executable, 'main.py'],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=os.path.dirname(os.path.abspath(__file__))
            )
            for line in process.stdout:
                line = line.strip()
                if line:
                    with experiment_lock:
                        experiment_status['log'].append(line)
            process.wait()
        except Exception as e:
            with experiment_lock:
                experiment_status['log'].append(f'ERROR: {e}')
        finally:
            with experiment_lock:
                experiment_status['running'] = False
                experiment_status['log'].append('✅ Experiment complete.')

    threading.Thread(target=run, daemon=True).start()
    return jsonify({'started': True})


if __name__ == '__main__':
    os.makedirs('dashboard', exist_ok=True)
    print('\n  ✅  Dashboard running at http://localhost:5000\n')
    app.run(debug=False, port=5000)
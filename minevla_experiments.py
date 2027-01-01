"""Shared experiment selector for offline evaluation and visualization.
Training uses Hydra's existing experiment default directly. No GPU/Carla imports.
"""
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parent
CONFIG = REPO_ROOT / 'simlingo_training/config/config.yaml'
# Values are (scene_encoder_enabled, mine_bev_enabled, evaluation folder).
EXPERIMENTS = {
    'minevla': (True, True, 'minevla_epoch08_mining_env'),
    'minevla_no_bev': (True, False, 'minevla_no_bev'),
    'minevla_no_scene': (False, True, 'minevla_no_scene'),
}

def selected_experiment(config=CONFIG):
    with Path(config).open('r', encoding='utf-8') as f:
        doc = yaml.safe_load(f)
    names = [item['experiment'] for item in doc['defaults']
             if isinstance(item, dict) and 'experiment' in item]
    if len(names) != 1 or names[0] not in EXPERIMENTS:
        raise ValueError('Select exactly one experiment in {}: {}'.format(config, ', '.join(EXPERIMENTS)))
    return names[0]

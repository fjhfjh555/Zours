import sys
sys.path.insert(0, '.')
from train.stage1_pretrain import train_stage1

print("Testing Stage 1 import...")
try:
    from utils.common import load_config
    config = load_config('config/stage1_pretrain.yaml')
    print(f"Config loaded: d_model={config['model']['d_model']}")
    print("Stage 1 import successful!")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()

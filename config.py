"""
config.py
프로젝트 설정 및 상수 정의
"""

import os

# 경로 설정
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

# 디렉토리 생성
for directory in [DATA_DIR, MODEL_DIR, RESULTS_DIR]:
    os.makedirs(directory, exist_ok=True)

# 모델 하이퍼파라미터
MODEL_CONFIG = {
    'sequence_length': 60,      # 입력 시퀀스 길이 (일)
    'forecast_horizon': 7,      # 예측 기간 (일)
    'lstm_units': [128, 64, 32],  # LSTM 레이어 유닛 수
    'dense_units': [64, 32],    # Dense 레이어 유닛 수
    'dropout_rate': 0.2,        # Dropout 비율
    'recurrent_dropout': 0.2,   # Recurrent Dropout 비율
    'learning_rate': 0.001,     # 학습률
    'batch_size': 32,           # 배치 크기
    'epochs': 100,              # 최대 에포크 수
    'validation_split': 0.2,    # 검증 데이터 비율
}

# 데이터 설정
DATA_CONFIG = {
    'start_date': '2000-01-01',
    'end_date': '2023-12-31',
    'feature_columns': [
        'Temperature', 
        'Temperature_MA_7', 
        'Temperature_MA_30',
        'Temperature_Std_7', 
        'Month', 
        'DayOfYear'
    ],
    'target_column': 'Temperature',
    'train_ratio': 0.7,
    'val_ratio': 0.15,
    'test_ratio': 0.15,
}

# 콜백 설정
CALLBACK_CONFIG = {
    'early_stopping': {
        'monitor': 'val_loss',
        'patience': 15,
        'restore_best_weights': True
    },
    'reduce_lr': {
        'monitor': 'val_loss',
        'factor': 0.5,
        'patience': 10,
        'min_lr': 1e-7
    },
    'model_checkpoint': {
        'filepath': os.path.join(MODEL_DIR, 'best_model.h5'),
        'monitor': 'val_loss',
        'save_best_only': True
    }
}

# 시각화 설정
PLOT_CONFIG = {
    'figure_size': (15, 8),
    'dpi': 100,
    'style': 'seaborn-v0_8-darkgrid',
    'color_palette': 'Set2',
}

# 랜덤 시드
RANDOM_SEED = 42

# 로깅 설정
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'log_file': os.path.join(BASE_DIR, 'training.log')
}

# GPU 설정
USE_GPU = True
GPU_MEMORY_LIMIT = 4096  # MB
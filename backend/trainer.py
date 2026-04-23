"""
trainer.py — 독립 실행용 훈련 유틸리티 (노트북/스크립트 참고용)

NOTE: 현재 API와 CLI는 app.services.pipeline.ForecastPipelineService를 사용하며
이 모듈을 import하지 않는다. TensorBoard 로깅 등 추가 기능이 필요할 때 직접
호출해 쓰도록 남겨둔 legacy 헬퍼다.
"""

import os
import numpy as np
from tensorflow.keras import callbacks
from config import MODEL_CONFIG, CALLBACK_CONFIG, MODEL_DIR
import json
from datetime import datetime


class ModelTrainer:
    """
    모델 훈련 클래스
    """
    
    def __init__(self, model, config=None):
        self.model = model
        self.config = config or MODEL_CONFIG
        self.history = None
        
    def get_callbacks(self, log_dir=None):
        """
        훈련 콜백 설정
        """
        callback_list = []
        
        # Early Stopping
        early_stopping = callbacks.EarlyStopping(
            **CALLBACK_CONFIG['early_stopping'],
            verbose=1
        )
        callback_list.append(early_stopping)
        
        # Reduce Learning Rate
        reduce_lr = callbacks.ReduceLROnPlateau(
            **CALLBACK_CONFIG['reduce_lr'],
            verbose=1
        )
        callback_list.append(reduce_lr)
        
        # Model Checkpoint
        checkpoint_path = CALLBACK_CONFIG['model_checkpoint']['filepath']
        model_checkpoint = callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor=CALLBACK_CONFIG['model_checkpoint']['monitor'],
            save_best_only=CALLBACK_CONFIG['model_checkpoint']['save_best_only'],
            verbose=1
        )
        callback_list.append(model_checkpoint)
        
        # TensorBoard (선택적)
        if log_dir:
            tensorboard = callbacks.TensorBoard(
                log_dir=log_dir,
                histogram_freq=1,
                write_graph=True,
                update_freq='epoch'
            )
            callback_list.append(tensorboard)
        
        # CSV Logger
        csv_path = os.path.join(MODEL_DIR, 'training_log.csv')
        csv_logger = callbacks.CSVLogger(csv_path, append=True)
        callback_list.append(csv_logger)
        
        return callback_list
    
    def train(self, X_train, y_train, X_val, y_val, 
              epochs=None, batch_size=None, verbose=1):
        """
        모델 훈련
        """
        if epochs is None:
            epochs = self.config['epochs']
        if batch_size is None:
            batch_size = self.config['batch_size']
        
        # 로그 디렉토리 생성
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        log_dir = os.path.join(MODEL_DIR, 'logs', timestamp)
        os.makedirs(log_dir, exist_ok=True)
        
        # 콜백 설정
        callback_list = self.get_callbacks(log_dir=log_dir)
        
        print(f"\n{'='*60}")
        print(f"Training Configuration:")
        print(f"{'='*60}")
        print(f"Epochs: {epochs}")
        print(f"Batch size: {batch_size}")
        print(f"Training samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        print(f"Input shape: {X_train.shape[1:]}")
        print(f"Output shape: {y_train.shape[1:]}")
        print(f"{'='*60}\n")
        
        # 모델 훈련
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callback_list,
            verbose=verbose
        )
        
        # 훈련 결과 저장
        self.save_history(log_dir)
        
        return self.history
    
    def save_history(self, log_dir):
        """
        훈련 히스토리 저장
        """
        history_path = os.path.join(log_dir, 'history.json')
        
        # History를 직렬화 가능한 형태로 변환
        history_dict = {
            key: [float(val) for val in values]
            for key, values in self.history.history.items()
        }
        
        with open(history_path, 'w') as f:
            json.dump(history_dict, f, indent=4)
        
        print(f"\nTraining history saved to: {history_path}")
    
    def load_history(self, history_path):
        """
        훈련 히스토리 로드
        """
        with open(history_path, 'r') as f:
            history_dict = json.load(f)
        
        return history_dict
    
    def evaluate(self, X_test, y_test, verbose=1):
        """
        모델 평가
        """
        results = self.model.evaluate(X_test, y_test, verbose=verbose)
        
        metrics = {}
        for name, value in zip(self.model.metrics_names, results):
            metrics[name] = value
        
        print(f"\n{'='*60}")
        print(f"Test Set Evaluation:")
        print(f"{'='*60}")
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")
        print(f"{'='*60}\n")
        
        return metrics
    
    def predict(self, X, batch_size=None):
        """
        예측 수행
        """
        if batch_size is None:
            batch_size = self.config['batch_size']
        
        predictions = self.model.predict(X, batch_size=batch_size, verbose=0)
        return predictions
    
    def save_model(self, filepath=None):
        """
        모델 저장
        """
        if filepath is None:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            filepath = os.path.join(MODEL_DIR, f'model_{timestamp}.h5')
        
        self.model.save(filepath)
        print(f"Model saved to: {filepath}")
        
        return filepath
    
    def load_model(self, filepath):
        """
        모델 로드
        """
        from tensorflow.keras.models import load_model
        
        self.model = load_model(filepath)
        print(f"Model loaded from: {filepath}")
        
        return self.model


class EarlyStopping:
    """
    커스텀 Early Stopping (추가 기능)
    """
    
    def __init__(self, patience=10, min_delta=0, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, val_loss):
        score = -val_loss if self.mode == 'min' else val_loss
        
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
        
        return self.early_stop


if __name__ == "__main__":
    # Trainer 테스트
    from model_builder import LSTMModelBuilder
    import numpy as np
    
    # 더미 데이터 생성
    n_samples = 1000
    sequence_length = 60
    n_features = 6
    forecast_horizon = 7
    
    X_train = np.random.randn(n_samples, sequence_length, n_features)
    y_train = np.random.randn(n_samples, forecast_horizon)
    X_val = np.random.randn(200, sequence_length, n_features)
    y_val = np.random.randn(200, forecast_horizon)
    X_test = np.random.randn(200, sequence_length, n_features)
    y_test = np.random.randn(200, forecast_horizon)
    
    # 모델 빌드
    builder = LSTMModelBuilder()
    model = builder.get_model(model_type='lstm', input_shape=(sequence_length, n_features))
    
    # Trainer 초기화
    trainer = ModelTrainer(model)
    
    # 훈련
    print("Starting training...")
    history = trainer.train(X_train, y_train, X_val, y_val, epochs=5, batch_size=32)
    
    # 평가
    print("\nEvaluating model...")
    metrics = trainer.evaluate(X_test, y_test)
    
    # 예측
    print("\nMaking predictions...")
    predictions = trainer.predict(X_test[:5])
    print(f"Predictions shape: {predictions.shape}")
    
    # 모델 저장
    model_path = trainer.save_model()
    print(f"\nModel saved successfully to: {model_path}")
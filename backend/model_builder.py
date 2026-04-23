"""
model_builder.py
TensorFlow 2.0 LSTM 모델 구축
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam

# 랜덤 시드 설정
RANDOM_SEED = 42
tf.random.set_seed(RANDOM_SEED)


class LSTMModelBuilder:
    """
    LSTM 모델 빌더
    """
    
    def __init__(self, 
                 sequence_length=60,
                 forecast_horizon=7,
                 lstm_units=[128, 64, 32],
                 dense_units=[64, 32],
                 dropout_rate=0.2,
                 learning_rate=0.001):
        
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        self.lstm_units = lstm_units
        self.dense_units = dense_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        
    def build_lstm_model(self, input_shape):
        """
        LSTM 모델 구축
        """
        model = models.Sequential(name='LSTM_Temperature_Forecast')
        
        # 첫 번째 LSTM 레이어
        model.add(layers.LSTM(
            units=self.lstm_units[0],
            return_sequences=True,
            input_shape=input_shape,
            dropout=self.dropout_rate,
            recurrent_dropout=self.dropout_rate,
            name='lstm_1'
        ))
        model.add(layers.BatchNormalization(name='bn_1'))
        
        # 두 번째 LSTM 레이어
        model.add(layers.LSTM(
            units=self.lstm_units[1],
            return_sequences=True,
            dropout=self.dropout_rate,
            recurrent_dropout=self.dropout_rate,
            name='lstm_2'
        ))
        model.add(layers.BatchNormalization(name='bn_2'))
        
        # 세 번째 LSTM 레이어
        model.add(layers.LSTM(
            units=self.lstm_units[2],
            dropout=self.dropout_rate,
            recurrent_dropout=self.dropout_rate,
            name='lstm_3'
        ))
        model.add(layers.BatchNormalization(name='bn_3'))
        
        # Dense 레이어들
        # dropout_rate는 상위 레이어에서 하위로 갈수록 0.1씩 증가 —
        # 출력에 가까운 레이어일수록 정규화를 더 강하게 거는 의도.
        for i, units in enumerate(self.dense_units):
            model.add(layers.Dense(
                units=units,
                activation='relu',
                name=f'dense_{i+1}'
            ))
            model.add(layers.Dropout(
                rate=self.dropout_rate + 0.1 * i,
                name=f'dropout_{i+1}'
            ))
        
        # 출력 레이어
        model.add(layers.Dense(
            units=self.forecast_horizon,
            activation='linear',
            name='output'
        ))
        
        return model
    
    def build_bidirectional_lstm(self, input_shape):
        """
        Bidirectional LSTM 모델 구축 (lstm_units 길이만큼 레이어 적층)
        """
        model = models.Sequential(name='BiLSTM_Temperature_Forecast')

        for i, units in enumerate(self.lstm_units):
            return_seq = i < len(self.lstm_units) - 1
            lstm_layer = layers.LSTM(
                units=units,
                return_sequences=return_seq,
                dropout=self.dropout_rate,
                recurrent_dropout=self.dropout_rate,
            )
            if i == 0:
                model.add(layers.Bidirectional(
                    lstm_layer, input_shape=input_shape, name=f'bilstm_{i+1}'
                ))
            else:
                model.add(layers.Bidirectional(lstm_layer, name=f'bilstm_{i+1}'))
            model.add(layers.BatchNormalization(name=f'bn_{i+1}'))

        for i, units in enumerate(self.dense_units):
            model.add(layers.Dense(units=units, activation='relu'))
            model.add(layers.Dropout(rate=self.dropout_rate + 0.1 * i))

        model.add(layers.Dense(units=self.forecast_horizon, activation='linear'))

        return model
    
    def build_gru_model(self, input_shape):
        """
        GRU 모델 구축
        """
        model = models.Sequential(name='GRU_Temperature_Forecast')
        
        # GRU 레이어들
        for i, units in enumerate(self.lstm_units):
            return_seq = i < len(self.lstm_units) - 1
            
            model.add(layers.GRU(
                units=units,
                return_sequences=return_seq,
                dropout=self.dropout_rate,
                recurrent_dropout=self.dropout_rate,
                name=f'gru_{i+1}'
            ))
            model.add(layers.BatchNormalization(name=f'bn_{i+1}'))
        
        # Dense 레이어들
        for i, units in enumerate(self.dense_units):
            model.add(layers.Dense(units=units, activation='relu'))
            model.add(layers.Dropout(rate=self.dropout_rate + 0.1 * i))
        
        # 출력 레이어
        model.add(layers.Dense(
            units=self.forecast_horizon,
            activation='linear'
        ))
        
        return model
    
    def compile_model(self, model):
        """
        모델 컴파일
        """
        # MAPE는 제외: 타깃이 MinMax [0,1]로 스케일되어 분모가 0 근처일 때 발산한다.
        # 원 단위 MAPE는 evaluator가 inverse_transform 이후에 계산한다.
        model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae']
        )

        return model
    
    def get_model(self, model_type='lstm', input_shape=None):
        """
        모델 타입에 따라 모델 반환
        """
        if input_shape is None:
            input_shape = (self.sequence_length, 6)  # 기본 6개 특성
        
        print(f"\nBuilding {model_type.upper()} model...")
        
        if model_type == 'lstm':
            model = self.build_lstm_model(input_shape)
        elif model_type == 'bilstm':
            model = self.build_bidirectional_lstm(input_shape)
        elif model_type == 'gru':
            model = self.build_gru_model(input_shape)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # 모델 컴파일
        model = self.compile_model(model)
        
        return model


if __name__ == "__main__":
    # 모델 빌더 테스트
    builder = LSTMModelBuilder()
    
    # 입력 shape
    input_shape = (60, 6)  # (sequence_length, n_features)
    
    # LSTM 모델
    print("="*60)
    model = builder.get_model(model_type='lstm', input_shape=input_shape)
    model.summary()
    
    print(f"\nTotal parameters: {model.count_params():,}")

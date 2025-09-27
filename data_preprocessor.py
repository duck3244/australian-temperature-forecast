"""
data_preprocessor.py
데이터 전처리 및 특성 엔지니어링
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42


class DataPreprocessor:
    """
    시계열 데이터 전처리 클래스
    """
    
    def __init__(self, sequence_length=60, forecast_horizon=7):
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.feature_columns = [
            'Temperature', 'Temperature_MA_7', 'Temperature_MA_30',
            'Temperature_Std_7', 'Month', 'DayOfYear'
        ]
        
    def engineer_features(self, df):
        """
        특성 엔지니어링
        """
        df = df.copy()
        
        # 이동 평균
        df['Temperature_MA_7'] = df['Temperature'].rolling(window=7, min_periods=1).mean()
        df['Temperature_MA_30'] = df['Temperature'].rolling(window=30, min_periods=1).mean()
        
        # 표준편차 (변동성)
        df['Temperature_Std_7'] = df['Temperature'].rolling(window=7, min_periods=1).std()
        
        # 결측치 처리
        df = df.fillna(method='bfill').fillna(method='ffill')
        
        print(f"Engineered features: {df.shape}")
        print(f"Features: {df.columns.tolist()}")
        
        return df
    
    def create_sequences(self, df):
        """
        LSTM용 시퀀스 생성
        """
        # 특성 선택
        available_features = [col for col in self.feature_columns if col in df.columns]
        feature_data = df[available_features].values
        
        # 데이터 스케일링
        scaled_data = self.scaler.fit_transform(feature_data)
        
        X, y = [], []
        
        for i in range(self.sequence_length, len(scaled_data) - self.forecast_horizon + 1):
            # 입력 시퀀스
            X.append(scaled_data[i-self.sequence_length:i])
            
            # 타겟 (forecast_horizon 기간의 온도)
            y.append(scaled_data[i:i+self.forecast_horizon, 0])  # 온도만 추출
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"Sequence shapes: X={X.shape}, y={y.shape}")
        
        return X, y
    
    def split_data(self, X, y, train_ratio=0.7, val_ratio=0.15, shuffle=False):
        """
        데이터 분할 (train/val/test)
        """
        test_ratio = 1 - train_ratio - val_ratio
        
        # Train/Temp 분할
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, 
            test_size=(val_ratio + test_ratio),
            random_state=RANDOM_SEED,
            shuffle=shuffle
        )
        
        # Val/Test 분할
        val_test_ratio = test_ratio / (val_ratio + test_ratio)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=val_test_ratio,
            random_state=RANDOM_SEED,
            shuffle=shuffle
        )
        
        print(f"Train: X={X_train.shape}, y={y_train.shape}")
        print(f"Val: X={X_val.shape}, y={y_val.shape}")
        print(f"Test: X={X_test.shape}, y={y_test.shape}")
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
    
    def inverse_transform(self, data):
        """
        스케일링 역변환
        """
        # 원래 특성 개수에 맞춰 더미 배열 생성
        n_features = len(self.feature_columns)
        
        if data.ndim == 1:
            # 1D 배열
            dummy = np.zeros((len(data), n_features))
            dummy[:, 0] = data
        elif data.ndim == 2:
            # 2D 배열 (batch_size, forecast_horizon)
            original_shape = data.shape
            data_flat = data.flatten()
            dummy = np.zeros((len(data_flat), n_features))
            dummy[:, 0] = data_flat

            # 역변환
            inv_data = self.scaler.inverse_transform(dummy)[:, 0]
            return inv_data.reshape(original_shape)
        else:
            raise ValueError(f"Unexpected data shape: {data.shape}")

        # 역변환 (1D의 경우)
        inv_data = self.scaler.inverse_transform(dummy)[:, 0]

        return inv_data

    def get_last_sequence(self, df):
        """
        마지막 시퀀스 추출 (미래 예측용)
        """
        # 특성 선택
        available_features = [col for col in self.feature_columns if col in df.columns]
        feature_data = df[available_features].tail(self.sequence_length).values

        # 스케일링
        scaled_data = self.scaler.transform(feature_data)

        return scaled_data.reshape(1, self.sequence_length, -1)


class DataLoader:
    """
    데이터 로딩 클래스
    """

    @staticmethod
    def load_csv(filepath):
        """
        CSV 파일 로드
        """
        df = pd.read_csv(filepath)

        # 날짜 컬럼 변환
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.sort_values('Date')

        print(f"Loaded data from: {filepath}")
        print(f"Data shape: {df.shape}")

        return df

    @staticmethod
    def load_and_prepare(filepath, sequence_length=60, forecast_horizon=7):
        """
        데이터 로드 및 전처리
        """
        # 데이터 로드
        df = DataLoader.load_csv(filepath)

        # 전처리기 초기화
        preprocessor = DataPreprocessor(sequence_length, forecast_horizon)

        # 특성 엔지니어링
        df = preprocessor.engineer_features(df)

        return df, preprocessor


if __name__ == "__main__":
    # 전처리 예시
    from data_generator import AustralianTemperatureGenerator

    # 데이터 생성
    generator = AustralianTemperatureGenerator()
    df = generator.generate_temperature_data()

    # 전처리
    preprocessor = DataPreprocessor(sequence_length=60, forecast_horizon=7)
    df = preprocessor.engineer_features(df)

    # 시퀀스 생성
    X, y = preprocessor.create_sequences(df)

    # 데이터 분할
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = preprocessor.split_data(X, y)
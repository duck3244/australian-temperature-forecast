"""
data_preprocessor.py
데이터 전처리 및 특성 엔지니어링
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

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
        df = df.bfill().ffill()
        
        print(f"Engineered features: {df.shape}")
        print(f"Features: {df.columns.tolist()}")
        
        return df
    
    def _build_sequences(self, scaled_data):
        """
        스케일된 2D 배열에서 (X, y) 시퀀스 생성
        """
        X, y = [], []
        for i in range(self.sequence_length, len(scaled_data) - self.forecast_horizon + 1):
            X.append(scaled_data[i - self.sequence_length:i])
            y.append(scaled_data[i:i + self.forecast_horizon, 0])
        return np.array(X), np.array(y)

    def prepare_datasets(self, df, train_ratio=0.7, val_ratio=0.15):
        """
        시계열 순서로 분할 → train에만 scaler fit → 각 split에서 시퀀스 생성.
        val/test는 경계에서 sequence_length만큼의 과거 context를 포함한다
        (과거→미래 방향이므로 정보 누수 없음).
        """
        available_features = [col for col in self.feature_columns if col in df.columns]
        feature_data = df[available_features].values

        n = len(feature_data)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        # train에만 fit (데이터 누수 방지)
        train_raw = feature_data[:n_train]
        self.scaler.fit(train_raw)

        # 각 split에 transform 적용. val/test는 lookback window 포함.
        train_scaled = self.scaler.transform(train_raw)
        val_scaled = self.scaler.transform(
            feature_data[n_train - self.sequence_length: n_train + n_val]
        )
        test_scaled = self.scaler.transform(
            feature_data[n_train + n_val - self.sequence_length:]
        )

        X_train, y_train = self._build_sequences(train_scaled)
        X_val, y_val = self._build_sequences(val_scaled)
        X_test, y_test = self._build_sequences(test_scaled)

        print(f"Train: X={X_train.shape}, y={y_train.shape}")
        print(f"Val:   X={X_val.shape}, y={y_val.shape}")
        print(f"Test:  X={X_test.shape}, y={y_test.shape}")

        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
    
    def inverse_transform(self, data):
        """
        Temperature(첫 번째 특성)만 역변환. 입력 형상을 그대로 보존한다.
        """
        if data.ndim not in (1, 2):
            raise ValueError(f"Unexpected data shape: {data.shape}")

        n_features = len(self.feature_columns)
        original_shape = data.shape
        flat = data.reshape(-1)

        dummy = np.zeros((flat.size, n_features))
        dummy[:, 0] = flat

        inv = self.scaler.inverse_transform(dummy)[:, 0]
        return inv.reshape(original_shape)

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

    # 시퀀스 생성 + 시간순 분할 (train에만 scaler fit)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = preprocessor.prepare_datasets(df)
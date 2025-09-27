"""
main.py
호주 온도 예측 프로젝트 메인 실행 파일
Kaggle 기후 데이터 지원 추가
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# TensorFlow 설정
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from tensorflow.keras import callbacks

# 커스텀 모듈 임포트
from data_generator import AustralianTemperatureGenerator
from data_preprocessor import DataPreprocessor, DataLoader
from model_builder import LSTMModelBuilder
from evaluator import ModelEvaluator, ModelComparator

# 랜덤 시드 설정
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


class AustralianTemperaturePipeline:
    """
    전체 파이프라인 클래스
    """

    def __init__(self,
                 sequence_length=60,
                 forecast_horizon=7,
                 lstm_units=[128, 64, 32],
                 epochs=50,
                 batch_size=32):

        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        self.lstm_units = lstm_units
        self.epochs = epochs
        self.batch_size = batch_size

        self.df = None
        self.preprocessor = None
        self.model = None
        self.history = None
        self.evaluator = None

    def run_full_pipeline(self, model_type='lstm', use_saved_data=False, data_path=None,
                         use_kaggle_data=False, kaggle_csv_path=None, country=None):
        """
        전체 파이프라인 실행
        """
        print("\n" + "="*80)
        print(" TEMPERATURE FORECASTING PIPELINE ".center(80))
        if use_kaggle_data:
            print(" Using Kaggle Climate Data ".center(80))
        print("="*80 + "\n")

        # 1. 데이터 준비
        print("STEP 1: Data Preparation")
        print("-" * 80)
        self.df = self._prepare_data(use_saved_data, data_path, use_kaggle_data, kaggle_csv_path, country)
        print(f"✓ Data loaded: {self.df.shape}\n")

        # 2. 데이터 전처리
        print("STEP 2: Data Preprocessing")
        print("-" * 80)
        X, y, splits = self._preprocess_data()
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = splits
        print(f"✓ Data preprocessed successfully\n")

        # 3. 모델 구축
        print("STEP 3: Model Building")
        print("-" * 80)
        self.model = self._build_model(model_type, X_train.shape[1:])
        print(f"✓ Model built: {model_type.upper()}\n")

        # 4. 모델 훈련
        print("STEP 4: Model Training")
        print("-" * 80)
        self.history = self._train_model(X_train, y_train, X_val, y_val)
        print("✓ Training completed\n")

        # 5. 모델 평가
        print("STEP 5: Model Evaluation")
        print("-" * 80)
        self.evaluator = ModelEvaluator()
        y_pred = self.model.predict(X_test, verbose=0)

        # 역변환
        y_test_orig = self.preprocessor.inverse_transform(y_test)
        y_pred_orig = self.preprocessor.inverse_transform(y_pred)

        results = self.evaluator.comprehensive_evaluation(y_test_orig, y_pred_orig)
        self.evaluator.print_results(results)

        # 6. 미래 예측
        print("STEP 6: Future Forecasting")
        print("-" * 80)
        future_forecast = self._forecast_future()

        # 7. 모델 저장
        print("\nSTEP 7: Model Saving")
        print("-" * 80)
        model_path = self._save_model()
        print(f"✓ Model saved to: {model_path}\n")

        print("="*80)
        print(" PIPELINE COMPLETED SUCCESSFULLY ".center(80))
        print("="*80 + "\n")

        return {
            'model': self.model,
            'results': results,
            'future_forecast': future_forecast,
            'model_path': model_path
        }

    def _prepare_data(self, use_saved_data, data_path, use_kaggle_data=False, kaggle_csv_path=None, country=None):
        """
        데이터 준비
        """
        if use_kaggle_data and kaggle_csv_path:
            # Kaggle 데이터 사용
            from kaggle_data_loader import KaggleClimateDataLoader

            print(f"Loading Kaggle dataset from: {kaggle_csv_path}")
            if country:
                print(f"Filtering for country: {country}")

            loader = KaggleClimateDataLoader()
            df = loader.load_csv(kaggle_csv_path)
            df = loader.prepare_global_temperature_data(df, country=country)
            df = loader.handle_missing_values(df, method='interpolate')

            # 일별 데이터가 아니면 리샘플링
            date_diff = (df['Date'].max() - df['Date'].min()).days
            if len(df) < date_diff * 0.5:  # 데이터 포인트가 절반 이하면 리샘플링
                print("Resampling to daily data...")
                df = loader.resample_to_daily(df)

            # 처리된 데이터 저장
            save_path = loader.save_processed_data(df, 'kaggle_processed_data.csv')

        elif use_saved_data and data_path and os.path.exists(data_path):
            df = DataLoader.load_csv(data_path)
        else:
            print("Generating simulated temperature data...")
            generator = AustralianTemperatureGenerator(
                start_date='2000-01-01',
                end_date='2023-12-31'
            )
            df = generator.generate_temperature_data()

            # 데이터 저장
            save_path = generator.save_data(df)

        return df

    def _preprocess_data(self):
        """
        데이터 전처리
        """
        self.preprocessor = DataPreprocessor(
            sequence_length=self.sequence_length,
            forecast_horizon=self.forecast_horizon
        )

        # 특성 엔지니어링
        self.df = self.preprocessor.engineer_features(self.df)

        # 시퀀스 생성
        X, y = self.preprocessor.create_sequences(self.df)

        # 데이터 분할
        splits = self.preprocessor.split_data(X, y, shuffle=False)

        return X, y, splits

    def _build_model(self, model_type, input_shape):
        """
        모델 구축
        """
        builder = LSTMModelBuilder(
            sequence_length=self.sequence_length,
            forecast_horizon=self.forecast_horizon,
            lstm_units=self.lstm_units
        )
        model = builder.get_model(model_type=model_type, input_shape=input_shape)

        print(f"\nModel Summary:")
        model.summary()

        return model

    def _train_model(self, X_train, y_train, X_val, y_val):
        """
        모델 훈련
        """
        # 디렉토리 생성
        os.makedirs('models', exist_ok=True)

        # 콜백 설정
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        )

        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=1e-7,
            verbose=1
        )

        model_checkpoint = callbacks.ModelCheckpoint(
            filepath='models/best_model.h5',
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )

        callback_list = [early_stopping, reduce_lr, model_checkpoint]

        print(f"Training configuration:")
        print(f"  Epochs: {self.epochs}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Validation samples: {len(X_val)}\n")

        # 모델 훈련
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=callback_list,
            verbose=1
        )

        return history

    def _forecast_future(self):
        """
        미래 예측
        """
        # 마지막 시퀀스 추출
        last_sequence = self.preprocessor.get_last_sequence(self.df)

        # 예측
        future_pred = self.model.predict(last_sequence, verbose=0)

        # 역변환
        future_pred_orig = self.preprocessor.inverse_transform(future_pred)

        # 미래 날짜 생성
        last_date = self.df['Date'].iloc[-1]
        future_dates = pd.date_range(
            start=last_date + timedelta(days=1),
            periods=self.forecast_horizon,
            freq='D'
        )

        # 예측 결과 출력
        print("\nFuture Temperature Forecast:")
        print("-" * 50)
        for date, temp in zip(future_dates, future_pred_orig.flatten()):
            print(f"  {date.strftime('%Y-%m-%d')}: {temp:.1f}°C")
        print()

        return {
            'dates': future_dates,
            'temperatures': future_pred_orig.flatten()
        }

    def _save_model(self):
        """
        모델 저장
        """
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        filepath = f'models/model_{timestamp}.h5'

        self.model.save(filepath)

        return filepath

    def compare_models(self, model_types=['lstm', 'bilstm', 'gru']):
        """
        여러 모델 비교
        """
        print("\n" + "="*80)
        print(" MODEL COMPARISON ".center(80))
        print("="*80 + "\n")

        # 데이터 준비
        if self.df is None:
            self.df = self._prepare_data(False, None)

        X, y, splits = self._preprocess_data()
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = splits

        # 비교 객체
        comparator = ModelComparator()

        # 각 모델 훈련 및 평가
        for model_type in model_types:
            print(f"\nTraining {model_type.upper()} model...")
            print("-" * 80)

            # 모델 구축
            model = self._build_model(model_type, X_train.shape[1:])

            # 간단한 훈련
            model.fit(X_train, y_train,
                     validation_data=(X_val, y_val),
                     epochs=30,
                     batch_size=32,
                     verbose=0)

            # 예측
            y_pred = model.predict(X_test, verbose=0)

            # 역변환
            y_test_orig = self.preprocessor.inverse_transform(y_test)
            y_pred_orig = self.preprocessor.inverse_transform(y_pred)

            # 결과 추가
            comparator.add_model_results(model_type.upper(), y_test_orig, y_pred_orig)

            print(f"✓ {model_type.upper()} completed")

        # 비교 결과
        print("\n")
        best_models = comparator.compare_models()

        # 결과 저장
        comparator.save_comparison()

        return comparator.model_results


def main():
    """
    메인 함수
    """
    print("\n" + "🌡️  Temperature Forecasting with LSTM  🌡️".center(80))
    print("="*80)

    # 파이프라인 초기화
    pipeline = AustralianTemperaturePipeline(
        sequence_length=60,
        forecast_horizon=7,
        lstm_units=[128, 64, 32],
        epochs=50,
        batch_size=32
    )

    # ========================================
    # 옵션 선택
    # ========================================

    # 옵션 1: 시뮬레이션 데이터 사용 (기본)
    print("\n📊 Using simulated temperature data")
    results = pipeline.run_full_pipeline(
        model_type='lstm',
        use_saved_data=False
    )

    # ========================================
    # 옵션 2: Kaggle 데이터 사용
    # ========================================
    # 아래 주석을 해제하고 실제 CSV 파일 경로를 입력하세요

    # 2-1. 전역 온도 데이터
    # print("\n🌍 Using Kaggle Global Temperature Data")
    # results = pipeline.run_full_pipeline(
    #     model_type='lstm',
    #     use_kaggle_data=True,
    #     kaggle_csv_path='data/GlobalTemperatures.csv'
    # )

    # 2-2. 국가별 온도 데이터
    # print("\n🌏 Using Kaggle Country Temperature Data - Australia")
    # results = pipeline.run_full_pipeline(
    #     model_type='lstm',
    #     use_kaggle_data=True,
    #     kaggle_csv_path='data/GlobalLandTemperaturesByCountry.csv',
    #     country='Australia'
    # )

    # 2-3. 도시별 온도 데이터
    # print("\n🏙️ Using Kaggle City Temperature Data - Sydney")
    # results = pipeline.run_full_pipeline(
    #     model_type='lstm',
    #     use_kaggle_data=True,
    #     kaggle_csv_path='data/GlobalLandTemperaturesByCity.csv',
    #     country='Australia'
    # )

    # ========================================
    # 옵션 3: 여러 모델 비교 (선택사항)
    # ========================================
    # print("\n🔬 Comparing multiple models...")
    # comparison = pipeline.compare_models(model_types=['lstm', 'bilstm', 'gru'])

    return results


if __name__ == "__main__":
    results = main()
    print("\n✅ Program completed successfully!")
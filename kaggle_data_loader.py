"""
kaggle_data_loader.py
Kaggle 기후 변화 데이터셋 로더
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime


class KaggleClimateDataLoader:
    """
    Kaggle 기후 변화 데이터셋 로더 클래스
    """
    
    def __init__(self):
        self.df = None
        self.country_filter = None
        
    def load_csv(self, filepath):
        """
        CSV 파일 로드
        """
        print(f"Loading data from: {filepath}")
        self.df = pd.read_csv(filepath)
        print(f"Data shape: {self.df.shape}")
        print(f"Columns: {self.df.columns.tolist()}")
        print(f"\nFirst few rows:")
        print(self.df.head())
        
        return self.df
    
    def prepare_global_temperature_data(self, df, country=None, city=None):
        """
        전역 온도 데이터 준비
        - 다양한 Kaggle 데이터셋 형식 지원
        """
        df = df.copy()
        
        # 컬럼명 정규화 (대소문자, 공백 처리)
        df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
        
        print(f"\nProcessing columns: {df.columns.tolist()}")
        
        # 날짜 컬럼 찾기
        date_columns = [col for col in df.columns if any(x in col for x in ['date', 'dt', 'year', 'time'])]
        
        # 온도 컬럼 찾기
        temp_columns = [col for col in df.columns if any(x in col for x in ['temp', 'temperature', 'avg', 'mean'])]
        
        print(f"Date columns found: {date_columns}")
        print(f"Temperature columns found: {temp_columns}")
        
        # 데이터셋 타입 감지 및 처리
        processed_df = None
        
        # 타입 1: Year, Month, Day 컬럼이 있는 경우
        if 'year' in df.columns and 'month' in df.columns:
            processed_df = self._process_year_month_format(df, temp_columns)
        
        # 타입 2: dt/date 컬럼이 있는 경우
        elif len(date_columns) > 0:
            processed_df = self._process_date_format(df, date_columns[0], temp_columns)
        
        # 타입 3: 국가별 데이터
        if country and 'country' in df.columns:
            df = df[df['country'].str.lower() == country.lower()]
            print(f"Filtered for country: {country}, rows: {len(df)}")
        
        # 도시별 필터링
        if city and 'city' in df.columns:
            df = df[df['city'].str.lower() == city.lower()]
            print(f"Filtered for city: {city}, rows: {len(df)}")
        
        if processed_df is not None:
            df = processed_df
        
        # 최종 데이터 검증
        if 'Date' not in df.columns or 'Temperature' not in df.columns:
            raise ValueError("Could not process data. Required 'Date' and 'Temperature' columns not found.")
        
        # 정렬 및 정리
        df = df.sort_values('Date').reset_index(drop=True)
        
        print(f"\nProcessed data shape: {df.shape}")
        print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
        print(f"Temperature range: {df['Temperature'].min():.2f}°C to {df['Temperature'].max():.2f}°C")
        
        return df
    
    def _process_year_month_format(self, df, temp_columns):
        """
        Year, Month 형식 데이터 처리
        """
        print("Processing Year-Month format data...")
        
        # 날짜 생성
        if 'day' in df.columns:
            df['Date'] = pd.to_datetime(df[['year', 'month', 'day']])
        else:
            # Day가 없으면 1일로 설정
            df['day'] = 1
            df['Date'] = pd.to_datetime(df[['year', 'month', 'day']])
        
        # 온도 컬럼 선택
        if len(temp_columns) > 0:
            # 평균 온도 우선 선택
            avg_temp_cols = [col for col in temp_columns if 'avg' in col or 'mean' in col]
            if avg_temp_cols:
                df['Temperature'] = df[avg_temp_cols[0]]
            else:
                df['Temperature'] = df[temp_columns[0]]
        else:
            raise ValueError("No temperature column found")
        
        # 필요한 컬럼만 선택
        result_df = pd.DataFrame({
            'Date': df['Date'],
            'Temperature': df['Temperature'],
            'Year': df['year'],
            'Month': df['month'],
            'Day': df.get('day', 1),
            'DayOfYear': df['Date'].dt.dayofyear,
            'DayOfWeek': df['Date'].dt.dayofweek,
            'Quarter': df['Date'].dt.quarter
        })
        
        return result_df
    
    def _process_date_format(self, df, date_col, temp_columns):
        """
        Date 컬럼이 있는 형식 데이터 처리
        """
        print(f"Processing Date format data using column: {date_col}")
        
        # 날짜 변환
        df['Date'] = pd.to_datetime(df[date_col])
        
        # 온도 컬럼 선택
        if len(temp_columns) > 0:
            df['Temperature'] = df[temp_columns[0]]
        else:
            raise ValueError("No temperature column found")
        
        # 결과 데이터프레임 생성
        result_df = pd.DataFrame({
            'Date': df['Date'],
            'Temperature': df['Temperature'],
            'Year': df['Date'].dt.year,
            'Month': df['Date'].dt.month,
            'Day': df['Date'].dt.day,
            'DayOfYear': df['Date'].dt.dayofyear,
            'DayOfWeek': df['Date'].dt.dayofweek,
            'Quarter': df['Date'].dt.quarter
        })
        
        return result_df
    
    def handle_missing_values(self, df, method='interpolate'):
        """
        결측치 처리
        """
        print(f"\nHandling missing values using method: {method}")
        print(f"Missing values before: {df['Temperature'].isna().sum()}")
        
        if method == 'interpolate':
            df['Temperature'] = df['Temperature'].interpolate(method='linear')
        elif method == 'forward_fill':
            df['Temperature'] = df['Temperature'].fillna(method='ffill')
        elif method == 'backward_fill':
            df['Temperature'] = df['Temperature'].fillna(method='bfill')
        elif method == 'mean':
            df['Temperature'] = df['Temperature'].fillna(df['Temperature'].mean())
        
        # 남은 결측치 제거
        df = df.dropna(subset=['Temperature'])
        
        print(f"Missing values after: {df['Temperature'].isna().sum()}")
        print(f"Final data shape: {df.shape}")
        
        return df
    
    def resample_to_daily(self, df):
        """
        월별/연도별 데이터를 일별로 리샘플링
        """
        print("\nResampling to daily data...")
        
        df = df.set_index('Date')
        df_daily = df.resample('D').interpolate(method='linear')
        df_daily = df_daily.reset_index()
        
        # 날짜 관련 컬럼 재생성
        df_daily['Year'] = df_daily['Date'].dt.year
        df_daily['Month'] = df_daily['Date'].dt.month
        df_daily['Day'] = df_daily['Date'].dt.day
        df_daily['DayOfYear'] = df_daily['Date'].dt.dayofyear
        df_daily['DayOfWeek'] = df_daily['Date'].dt.dayofweek
        df_daily['Quarter'] = df_daily['Date'].dt.quarter
        
        print(f"Resampled data shape: {df_daily.shape}")
        
        return df_daily
    
    def save_processed_data(self, df, filename='kaggle_processed_data.csv'):
        """
        처리된 데이터 저장
        """
        os.makedirs('data', exist_ok=True)
        filepath = os.path.join('data', filename)
        df.to_csv(filepath, index=False)
        print(f"\nProcessed data saved to: {filepath}")
        
        return filepath


def download_kaggle_dataset(dataset_name, download_path='data'):
    """
    Kaggle API를 사용하여 데이터셋 다운로드
    
    사전 준비:
    1. Kaggle API 설치: pip install kaggle
    2. Kaggle API 토큰 설정: ~/.kaggle/kaggle.json
    """
    try:
        import kaggle
        
        print(f"Downloading Kaggle dataset: {dataset_name}")
        os.makedirs(download_path, exist_ok=True)
        
        kaggle.api.dataset_download_files(
            dataset_name,
            path=download_path,
            unzip=True
        )
        
        print(f"Dataset downloaded to: {download_path}")
        
        # 다운로드된 파일 목록 반환
        files = os.listdir(download_path)
        csv_files = [f for f in files if f.endswith('.csv')]
        
        print(f"CSV files found: {csv_files}")
        
        return csv_files
        
    except ImportError:
        print("Kaggle API not installed. Install with: pip install kaggle")
        print("Then configure your API token at ~/.kaggle/kaggle.json")
        return None
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return None


if __name__ == "__main__":
    # 사용 예시
    
    # 방법 1: 직접 CSV 파일 로드
    loader = KaggleClimateDataLoader()
    
    # 파일 경로를 지정하여 로드
    csv_path = 'data/your_climate_data.csv'
    
    if os.path.exists(csv_path):
        # CSV 로드
        df = loader.load_csv(csv_path)
        
        # 데이터 처리
        df = loader.prepare_global_temperature_data(df, country='Australia')
        
        # 결측치 처리
        df = loader.handle_missing_values(df, method='interpolate')
        
        # 일별 데이터로 리샘플링 (필요시)
        # df = loader.resample_to_daily(df)
        
        # 저장
        loader.save_processed_data(df)
    
    # 방법 2: Kaggle API로 다운로드 (선택사항)
    # dataset_name = 'sachinsarkar/climate-change-global-temperature-data'
    # csv_files = download_kaggle_dataset(dataset_name)

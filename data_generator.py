"""
data_generator.py
호주 온도 데이터 생성 및 시뮬레이션
"""

import numpy as np
import pandas as pd
from datetime import datetime

# 랜덤 시드
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


class AustralianTemperatureGenerator:
    """
    호주 토지 온도 데이터 생성기
    """
    
    def __init__(self, start_date='2000-01-01', end_date='2023-12-31'):
        self.start_date = start_date
        self.end_date = end_date
    
    def generate_temperature_data(self):
        """
        시계열 온도 데이터 생성
        """
        date_range = pd.date_range(start=self.start_date, end=self.end_date, freq='D')
        n_days = len(date_range)
        
        # 시간 배열
        t = np.arange(n_days)
        
        # 계절성 패턴 (연간 주기)
        seasonal = self._generate_seasonal_pattern(t, n_days)
        
        # 장기 트렌드 (온난화)
        trend = self._generate_trend(t)
        
        # 랜덤 노이즈
        noise = self._generate_noise(n_days)
        
        # 기본 온도 (호주 평균)
        base_temp = 20
        
        # 온도 합성
        temperature = base_temp + seasonal + trend + noise
        
        # 극한 기상 현상 추가
        temperature = self._add_extreme_events(temperature, n_days)
        
        # 데이터프레임 생성
        df = self._create_dataframe(date_range, temperature)
        
        return df
    
    def _generate_seasonal_pattern(self, t, n_days):
        """
        계절성 패턴 생성
        """
        # 연간 주기
        annual = 10 * np.sin(2 * np.pi * t / 365.25)
        
        # 반년 주기 (계절 변화의 비대칭성)
        semi_annual = 5 * np.sin(4 * np.pi * t / 365.25)
        
        return annual + semi_annual
    
    def _generate_trend(self, t):
        """
        장기 트렌드 생성 (온난화 효과)
        """
        return 0.01 * t  # 약 0.01도/일 상승
    
    def _generate_noise(self, n_days):
        """
        랜덤 노이즈 생성
        """
        return np.random.normal(0, 2, n_days)
    
    def _add_extreme_events(self, temperature, n_days):
        """
        극한 기상 현상 추가
        """
        # 5% 확률로 극한 기온
        extreme_indices = np.random.choice(
            n_days, 
            size=int(n_days * 0.05), 
            replace=False
        )
        temperature[extreme_indices] += np.random.normal(0, 8, len(extreme_indices))
        
        return temperature
    
    def _create_dataframe(self, date_range, temperature):
        """
        데이터프레임 생성
        """
        df = pd.DataFrame({
            'Date': date_range,
            'Temperature': temperature,
            'Year': date_range.year,
            'Month': date_range.month,
            'Day': date_range.day,
            'DayOfYear': date_range.dayofyear,
            'DayOfWeek': date_range.dayofweek,
            'Quarter': date_range.quarter
        })
        
        return df
    
    def add_location_data(self, df, location='Sydney'):
        """
        지역별 특성 추가
        """
        # 지역별 기본 온도 조정
        location_adjustments = {
            'Sydney': 0,
            'Melbourne': -2,
            'Brisbane': 3,
            'Perth': 1,
            'Adelaide': -1,
            'Darwin': 8,
            'Hobart': -4
        }
        
        adjustment = location_adjustments.get(location, 0)
        df['Temperature'] = df['Temperature'] + adjustment
        df['Location'] = location
        
        return df
    
    def save_data(self, df, filename='australian_temperature_data.csv'):
        """
        데이터 저장
        """
        import os
        
        # data 디렉토리 생성
        os.makedirs('data', exist_ok=True)
        
        filepath = os.path.join('data', filename)
        df.to_csv(filepath, index=False)
        print(f"Data saved to: {filepath}")
        
        return filepath


if __name__ == "__main__":
    # 데이터 생성 예시
    generator = AustralianTemperatureGenerator()
    df = generator.generate_temperature_data()
    
    print(f"Generated data shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nData statistics:")
    print(df['Temperature'].describe())
    
    # 데이터 저장
    generator.save_data(df)

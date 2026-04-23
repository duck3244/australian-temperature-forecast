"""
visualizer.py — matplotlib 기반 시각화 유틸리티 (노트북/오프라인용)

NOTE: 웹 UI는 Recharts로 그리므로 API/CLI 경로에서 이 모듈을 사용하지 않는다.
분석/디버깅 목적으로 남긴 legacy 헬퍼.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from config import PLOT_CONFIG, RESULTS_DIR
import os

# 스타일 설정
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette(PLOT_CONFIG['color_palette'])


class TemperatureVisualizer:
    """
    온도 예측 시각화 클래스
    """
    
    def __init__(self, figsize=None, dpi=None):
        self.figsize = figsize or PLOT_CONFIG['figure_size']
        self.dpi = dpi or PLOT_CONFIG['dpi']
        
    def plot_temperature_series(self, df, title="Australian Land Temperature"):
        """
        온도 시계열 플롯
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        ax.plot(df['Date'], df['Temperature'], linewidth=0.8, alpha=0.7)
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Temperature (°C)', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def plot_seasonal_patterns(self, df):
        """
        계절성 패턴 시각화
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=self.dpi)
        
        # 월별 평균
        monthly_avg = df.groupby('Month')['Temperature'].mean()
        axes[0, 0].bar(monthly_avg.index, monthly_avg.values, color='skyblue')
        axes[0, 0].set_title('Average Temperature by Month', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Month')
        axes[0, 0].set_ylabel('Temperature (°C)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 계절별 박스플롯
        df['Season'] = df['Month'].map({
            12: 'Summer', 1: 'Summer', 2: 'Summer',
            3: 'Autumn', 4: 'Autumn', 5: 'Autumn',
            6: 'Winter', 7: 'Winter', 8: 'Winter',
            9: 'Spring', 10: 'Spring', 11: 'Spring'
        })
        df.boxplot(column='Temperature', by='Season', ax=axes[0, 1])
        axes[0, 1].set_title('Temperature Distribution by Season', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Season')
        axes[0, 1].set_ylabel('Temperature (°C)')
        plt.sca(axes[0, 1])
        plt.xticks(rotation=45)
        
        # 연도별 트렌드
        yearly_avg = df.groupby('Year')['Temperature'].mean()
        axes[1, 0].plot(yearly_avg.index, yearly_avg.values, marker='o', linewidth=2)
        axes[1, 0].set_title('Temperature Trend Over Years', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Year')
        axes[1, 0].set_ylabel('Temperature (°C)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 히트맵 (월별, 연도별)
        pivot_table = df.pivot_table(values='Temperature', index='Month', columns='Year', aggfunc='mean')
        sns.heatmap(pivot_table, cmap='RdYlBu_r', ax=axes[1, 1], cbar_kws={'label': 'Temperature (°C)'})
        axes[1, 1].set_title('Temperature Heatmap (Month vs Year)', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def plot_training_history(self, history):
        """
        훈련 히스토리 플롯
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=self.dpi)
        
        # Loss
        axes[0].plot(history.history['loss'], label='Training Loss', linewidth=2)
        axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
        axes[0].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].legend(loc='upper right')
        axes[0].grid(True, alpha=0.3)
        
        # MAE
        axes[1].plot(history.history['mae'], label='Training MAE', linewidth=2)
        axes[1].plot(history.history['val_mae'], label='Validation MAE', linewidth=2)
        axes[1].set_title('Model MAE', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('MAE', fontsize=12)
        axes[1].legend(loc='upper right')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def plot_predictions(self, dates, y_true, y_pred, title="Temperature Predictions"):
        """
        실제 vs 예측 온도 플롯
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        ax.plot(dates, y_true, label='Actual', alpha=0.8, linewidth=1.5, marker='o', markersize=3)
        ax.plot(dates, y_pred, label='Predicted', alpha=0.8, linewidth=1.5, marker='s', markersize=3)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Temperature (°C)', fontsize=12)
        ax.legend(loc='best', fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def plot_forecast_samples(self, y_true, y_pred, n_samples=5):
        """
        여러 예측 샘플 플롯
        """
        n_samples = min(n_samples, len(y_true))
        fig, axes = plt.subplots(n_samples, 1, figsize=(14, 3*n_samples), dpi=self.dpi)
        
        if n_samples == 1:
            axes = [axes]
        
        for i in range(n_samples):
            days = np.arange(1, len(y_true[i]) + 1)
            
            axes[i].plot(days, y_true[i], 'o-', label='Actual', alpha=0.7, linewidth=2)
            axes[i].plot(days, y_pred[i], 's-', label='Predicted', alpha=0.7, linewidth=2)
            
            axes[i].set_title(f'Forecast Sample {i+1}', fontsize=12, fontweight='bold')
            axes[i].set_xlabel('Day', fontsize=10)
            axes[i].set_ylabel('Temperature (°C)', fontsize=10)
            axes[i].legend(loc='best')
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def plot_residuals(self, y_true, y_pred):
        """
        잔차 분석 플롯
        """
        residuals = y_true.flatten() - y_pred.flatten()
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=self.dpi)
        
        # 잔차 vs 예측값
        axes[0, 0].scatter(y_pred.flatten(), residuals, alpha=0.5, s=20)
        axes[0, 0].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0, 0].set_title('Residuals vs Predicted Values', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Predicted Temperature (°C)')
        axes[0, 0].set_ylabel('Residuals (°C)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 잔차 히스토그램
        axes[0, 1].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
        axes[0, 1].axvline(x=0, color='r', linestyle='--', linewidth=2)
        axes[0, 1].set_title('Residuals Distribution', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Residuals (°C)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Q-Q 플롯
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot', fontsize=14, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 잔차 시계열
        axes[1, 1].plot(residuals, linewidth=0.5, alpha=0.7)
        axes[1, 1].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[1, 1].set_title('Residuals Over Time', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Sample Index')
        axes[1, 1].set_ylabel('Residuals (°C)')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def plot_future_forecast(self, historical_dates, historical_temps, 
                            future_dates, future_temps, n_historical=30):
        """
        미래 예측 플롯
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # 최근 historical 데이터
        recent_dates = historical_dates[-n_historical:]
        recent_temps = historical_temps[-n_historical:]
        
        # 플롯
        ax.plot(recent_dates, recent_temps, 'o-', 
                label='Historical', alpha=0.8, linewidth=2, markersize=5)
        ax.plot(future_dates, future_temps, 's-', 
                label='Forecast', alpha=0.8, linewidth=2, markersize=5, color='orange')
        
        # 수직선으로 경계 표시
        ax.axvline(x=historical_dates[-1], color='red', linestyle='--', 
                   linewidth=2, alpha=0.5, label='Forecast Start')
        
        ax.set_title('Temperature Forecast', fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Temperature (°C)', fontsize=12)
        ax.legend(loc='best', fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def plot_error_distribution(self, y_true, y_pred):
        """
        오차 분포 시각화
        """
        errors = np.abs(y_true.flatten() - y_pred.flatten())
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=self.dpi)
        
        # 절대 오차 분포
        axes[0].hist(errors, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
        axes[0].axvline(x=np.mean(errors), color='r', linestyle='--', 
                       linewidth=2, label=f'Mean: {np.mean(errors):.2f}')
        axes[0].axvline(x=np.median(errors), color='g', linestyle='--', 
                       linewidth=2, label=f'Median: {np.median(errors):.2f}')
        axes[0].set_title('Absolute Error Distribution', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Absolute Error (°C)')
        axes[0].set_ylabel('Frequency')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 누적 분포
        sorted_errors = np.sort(errors)
        cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors) * 100
        
        axes[1].plot(sorted_errors, cumulative, linewidth=2)
        axes[1].axhline(y=50, color='r', linestyle='--', alpha=0.5)
        axes[1].axhline(y=90, color='g', linestyle='--', alpha=0.5)
        axes[1].axhline(y=95, color='b', linestyle='--', alpha=0.5)
        axes[1].set_title('Cumulative Error Distribution', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Absolute Error (°C)')
        axes[1].set_ylabel('Cumulative Percentage (%)')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def plot_horizon_performance(self, horizon_metrics):
        """
        예측 기간별 성능 플롯
        """
        horizons = [m['horizon'] for m in horizon_metrics]
        mae_values = [m['mae'] for m in horizon_metrics]
        rmse_values = [m['rmse'] for m in horizon_metrics]
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=self.dpi)
        
        # MAE
        axes[0].plot(horizons, mae_values, 'o-', linewidth=2, markersize=8)
        axes[0].set_title('MAE by Forecast Horizon', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Forecast Horizon (Days)', fontsize=12)
        axes[0].set_ylabel('MAE (°C)', fontsize=12)
        axes[0].grid(True, alpha=0.3)
        
        # RMSE
        axes[1].plot(horizons, rmse_values, 's-', linewidth=2, markersize=8, color='orange')
        axes[1].set_title('RMSE by Forecast Horizon', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Forecast Horizon (Days)', fontsize=12)
        axes[1].set_ylabel('RMSE (°C)', fontsize=12)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def plot_model_comparison(self, model_results):
        """
        모델 비교 시각화
        """
        models = list(model_results.keys())
        metrics = ['mae', 'rmse', 'r2_score']
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=self.dpi)
        
        for idx, metric in enumerate(metrics):
            values = [model_results[model][metric] for model in models]
            
            axes[idx].bar(models, values, alpha=0.7, edgecolor='black')
            axes[idx].set_title(f'{metric.upper()} Comparison', fontsize=14, fontweight='bold')
            axes[idx].set_xlabel('Model', fontsize=12)
            axes[idx].set_ylabel(metric.upper(), fontsize=12)
            axes[idx].grid(True, alpha=0.3, axis='y')
            
            # 값 표시
            for i, v in enumerate(values):
                axes[idx].text(i, v, f'{v:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def save_figure(self, fig, filename, directory=None):
        """
        그림 저장
        """
        if directory is None:
            directory = RESULTS_DIR
        
        os.makedirs(directory, exist_ok=True)
        filepath = os.path.join(directory, filename)
        
        fig.savefig(filepath, dpi=self.dpi, bbox_inches='tight')
        print(f"Figure saved to: {filepath}")
        
        return filepath


if __name__ == "__main__":
    # 시각화 테스트
    from data_generator import AustralianTemperatureGenerator
    import numpy as np
    
    # 데이터 생성
    generator = AustralianTemperatureGenerator()
    df = generator.generate_temperature_data()
    
    # 시각화 객체 생성
    viz = TemperatureVisualizer()
    
    # 온도 시계열 플롯
    print("Plotting temperature series...")
    viz.plot_temperature_series(df)
    
    # 계절성 패턴 플롯
    print("Plotting seasonal patterns...")
    viz.plot_seasonal_patterns(df)
    
    # 예측 샘플 플롯 (더미 데이터)
    print("Plotting forecast samples...")
    n_samples = 5
    forecast_horizon = 7
    y_true = np.random.randn(n_samples, forecast_horizon) * 5 + 20
    y_pred = y_true + np.random.randn(n_samples, forecast_horizon) * 2
    
    viz.plot_forecast_samples(y_true, y_pred, n_samples=5)
    
    # 잔차 플롯
    print("Plotting residuals...")
    viz.plot_residuals(y_true, y_pred)
    
    # 오차 분포
    print("Plotting error distribution...")
    viz.plot_error_distribution(y_true, y_pred)
    
    print("\nVisualization tests completed!")
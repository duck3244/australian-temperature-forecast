"""
evaluator.py
모델 평가 및 메트릭 계산
"""

import numpy as np
from sklearn.metrics import (
    mean_absolute_error, 
    mean_squared_error,
    r2_score
)
import json
import os


class ModelEvaluator:
    """
    모델 성능 평가 클래스
    """
    
    def __init__(self):
        self.metrics = {}
        
    def calculate_metrics(self, y_true, y_pred):
        """
        다양한 평가 메트릭 계산
        """
        # Flatten arrays
        y_true_flat = y_true.flatten()
        y_pred_flat = y_pred.flatten()
        
        # 기본 메트릭
        mae = mean_absolute_error(y_true_flat, y_pred_flat)
        mse = mean_squared_error(y_true_flat, y_pred_flat)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true_flat, y_pred_flat)
        
        # MAPE (0으로 나누기 방지)
        mask = y_true_flat != 0
        if mask.sum() > 0:
            mape = np.mean(np.abs((y_true_flat[mask] - y_pred_flat[mask]) / y_true_flat[mask])) * 100
        else:
            mape = np.inf
        
        # 추가 메트릭
        max_error = np.max(np.abs(y_true_flat - y_pred_flat))
        median_ae = np.median(np.abs(y_true_flat - y_pred_flat))
        
        self.metrics = {
            'mae': float(mae),
            'mse': float(mse),
            'rmse': float(rmse),
            'r2_score': float(r2),
            'mape': float(mape),
            'max_error': float(max_error),
            'median_ae': float(median_ae)
        }
        
        return self.metrics
    
    def calculate_horizon_metrics(self, y_true, y_pred):
        """
        예측 기간별 메트릭 계산
        """
        n_horizons = y_true.shape[1] if y_true.ndim > 1 else 1
        horizon_metrics = []
        
        for i in range(n_horizons):
            y_true_h = y_true[:, i] if y_true.ndim > 1 else y_true
            y_pred_h = y_pred[:, i] if y_pred.ndim > 1 else y_pred
            
            mae = mean_absolute_error(y_true_h, y_pred_h)
            rmse = np.sqrt(mean_squared_error(y_true_h, y_pred_h))
            
            horizon_metrics.append({
                'horizon': i + 1,
                'mae': float(mae),
                'rmse': float(rmse)
            })
        
        return horizon_metrics
    
    def calculate_direction_accuracy(self, y_true, y_pred):
        """
        방향성 정확도 계산 (상승/하락 예측)
        """
        if y_true.ndim > 1:
            # 첫 번째 예측값만 사용
            y_true = y_true[:, 0]
            y_pred = y_pred[:, 0]
        
        # 이전 값이 필요하므로 샘플이 충분한지 확인
        if len(y_true) < 2:
            return 0.0
        
        true_direction = np.diff(y_true) > 0
        pred_direction = np.diff(y_pred) > 0
        
        direction_accuracy = np.mean(true_direction == pred_direction) * 100
        
        return float(direction_accuracy)
    
    def evaluate_residuals(self, y_true, y_pred):
        """
        잔차 분석
        """
        residuals = y_true.flatten() - y_pred.flatten()
        
        residual_stats = {
            'mean': float(np.mean(residuals)),
            'std': float(np.std(residuals)),
            'min': float(np.min(residuals)),
            'max': float(np.max(residuals)),
            'q25': float(np.percentile(residuals, 25)),
            'median': float(np.median(residuals)),
            'q75': float(np.percentile(residuals, 75))
        }
        
        return residual_stats
    
    def comprehensive_evaluation(self, y_true, y_pred, save_path=None):
        """
        종합 평가
        """
        results = {
            'basic_metrics': self.calculate_metrics(y_true, y_pred),
            'horizon_metrics': self.calculate_horizon_metrics(y_true, y_pred),
            'direction_accuracy': self.calculate_direction_accuracy(y_true, y_pred),
            'residual_analysis': self.evaluate_residuals(y_true, y_pred)
        }
        
        # 결과 저장
        if save_path:
            self.save_results(results, save_path)
        
        return results
    
    def save_results(self, results, filepath):
        """
        평가 결과 저장
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=4)
        
        print(f"Evaluation results saved to: {filepath}")
    
    def print_results(self, results=None):
        """
        평가 결과 출력
        """
        if results is None:
            results = {'basic_metrics': self.metrics}
        
        print(f"\n{'='*70}")
        print(f"{'MODEL EVALUATION RESULTS':^70}")
        print(f"{'='*70}\n")
        
        # 기본 메트릭
        if 'basic_metrics' in results:
            print("Basic Metrics:")
            print("-" * 50)
            for metric, value in results['basic_metrics'].items():
                print(f"  {metric.upper():15s}: {value:10.4f}")
        
        # 방향성 정확도
        if 'direction_accuracy' in results:
            print(f"\nDirection Accuracy: {results['direction_accuracy']:.2f}%")
        
        # 예측 기간별 메트릭
        if 'horizon_metrics' in results:
            print("\nHorizon-wise Metrics:")
            print("-" * 50)
            for hm in results['horizon_metrics']:
                print(f"  Day {hm['horizon']:2d} - MAE: {hm['mae']:.4f}, RMSE: {hm['rmse']:.4f}")
        
        # 잔차 분석
        if 'residual_analysis' in results:
            print("\nResidual Analysis:")
            print("-" * 50)
            for key, value in results['residual_analysis'].items():
                print(f"  {key.capitalize():15s}: {value:10.4f}")
        
        print(f"\n{'='*70}\n")


class ModelComparator:
    """
    여러 모델 비교 클래스
    """
    
    def __init__(self):
        self.model_results = {}
        
    def add_model_results(self, model_name, y_true, y_pred):
        """
        모델 결과 추가
        """
        evaluator = ModelEvaluator()
        metrics = evaluator.calculate_metrics(y_true, y_pred)
        
        self.model_results[model_name] = metrics
        
    def compare_models(self):
        """
        모델 비교
        """
        if not self.model_results:
            print("No models to compare!")
            return None
        
        print(f"\n{'='*80}")
        print(f"{'MODEL COMPARISON':^80}")
        print(f"{'='*80}\n")
        
        # 메트릭 이름들
        metric_names = list(next(iter(self.model_results.values())).keys())
        
        # 헤더 출력
        print(f"{'Model':<20}", end="")
        for metric in metric_names:
            print(f"{metric.upper():>12}", end="")
        print()
        print("-" * 80)
        
        # 각 모델 결과 출력
        for model_name, metrics in self.model_results.items():
            print(f"{model_name:<20}", end="")
            for metric in metric_names:
                print(f"{metrics[metric]:>12.4f}", end="")
            print()
        
        print(f"\n{'='*80}\n")
        
        # 최고 성능 모델 찾기
        best_models = {}
        for metric in metric_names:
            if metric in ['r2_score']:
                # R2는 높을수록 좋음
                best_model = max(self.model_results.items(), 
                               key=lambda x: x[1][metric])
            else:
                # 나머지는 낮을수록 좋음
                best_model = min(self.model_results.items(), 
                               key=lambda x: x[1][metric])
            
            best_models[metric] = best_model[0]
        
        print("Best Models by Metric:")
        print("-" * 50)
        for metric, model_name in best_models.items():
            print(f"  {metric.upper():15s}: {model_name}")
        print()
        
        return best_models
    
    def save_comparison(self, filepath='results/model_comparison.json'):
        """
        비교 결과 저장
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(self.model_results, f, indent=4)
        
        print(f"Comparison results saved to: {filepath}")


if __name__ == "__main__":
    # Evaluator 테스트
    
    # 더미 데이터 생성
    np.random.seed(42)
    n_samples = 100
    forecast_horizon = 7
    
    y_true = np.random.randn(n_samples, forecast_horizon) * 5 + 20
    y_pred = y_true + np.random.randn(n_samples, forecast_horizon) * 2
    
    # 평가자 초기화
    evaluator = ModelEvaluator()
    
    # 종합 평가
    results = evaluator.comprehensive_evaluation(y_true, y_pred)
    
    # 결과 출력
    evaluator.print_results(results)
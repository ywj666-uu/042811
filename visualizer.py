import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from datetime import datetime, timedelta
from pathlib import Path
import io
import base64
from config import EMOTION_CONFIG, GUI_CONFIG

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class EmotionVisualizer:
    def __init__(self, config=None, gui_config=None):
        self.config = config or EMOTION_CONFIG
        self.gui_config = gui_config or GUI_CONFIG
        self.emotions = self.config['emotions']
        self.emotion_cn = self.config['emotion_cn']
        self.colors = self.gui_config['chart_colors']
        
        self.emotion_order = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

    def create_emotion_heatmap(self, emotion_history, grid_size=(10, 10), save_path=None):
        if not emotion_history:
            return None
        
        grid = np.zeros(grid_size)
        
        time_steps = len(emotion_history)
        positions = np.linspace(0, grid_size[0] * grid_size[1] - 1, time_steps, dtype=int)
        
        for i, pos in enumerate(positions):
            row = pos // grid_size[1]
            col = pos % grid_size[1]
            
            emotion_data = emotion_history[i]
            emotion = emotion_data.get('emotion', 'neutral')
            confidence = emotion_data.get('confidence', 50)
            
            emotion_index = self.emotions.index(emotion) if emotion in self.emotions else 6
            intensity = (emotion_index + 1) * (confidence / 100)
            
            grid[row, col] = intensity
        
        fig, ax = plt.subplots(figsize=(8, 8))
        im = ax.imshow(grid, cmap='RdYlGn', interpolation='nearest')
        
        ax.set_xticks(np.arange(grid_size[1]))
        ax.set_yticks(np.arange(grid_size[0]))
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('情绪强度')
        ax.set_title('情绪热力图')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            return save_path
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        
        return buf

    def create_pie_chart(self, emotion_stats, save_path=None):
        if not emotion_stats or 'statistics' not in emotion_stats:
            return None
        
        stats = emotion_stats['statistics']
        
        labels = []
        sizes = []
        colors_list = []
        
        for emotion in self.emotion_order:
            if emotion in stats:
                labels.append(self.emotion_cn.get(emotion, emotion))
                sizes.append(stats[emotion]['count'])
                colors_list.append(self.colors.get(emotion, '#808080'))
        
        if not sizes or sum(sizes) == 0:
            return None
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        wedges, texts, autotexts = ax.pie(
            sizes,
            labels=labels,
            colors=colors_list,
            autopct='%1.1f%%',
            startangle=90,
            textprops={'fontsize': 12}
        )
        
        ax.axis('equal')
        ax.set_title('情绪分布统计图', fontsize=14, fontweight='bold')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            return save_path
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        
        return buf

    def create_bar_chart(self, emotion_stats, save_path=None):
        if not emotion_stats or 'statistics' not in emotion_stats:
            return None
        
        stats = emotion_stats['statistics']
        
        emotions_list = []
        counts = []
        avg_confidences = []
        colors_list = []
        
        for emotion in self.emotion_order:
            if emotion in stats:
                emotions_list.append(self.emotion_cn.get(emotion, emotion))
                counts.append(stats[emotion]['count'])
                avg_confidences.append(stats[emotion]['avg_confidence'])
                colors_list.append(self.colors.get(emotion, '#808080'))
        
        if not emotions_list:
            return None
        
        x = np.arange(len(emotions_list))
        width = 0.35
        
        fig, ax1 = plt.subplots(figsize=(12, 6))
        
        bars = ax1.bar(x - width/2, counts, width, color=colors_list, alpha=0.7, label='次数')
        ax1.set_xlabel('情绪类型')
        ax1.set_ylabel('出现次数', color='tab:blue')
        ax1.tick_params(axis='y', labelcolor='tab:blue')
        ax1.set_xticks(x)
        ax1.set_xticklabels(emotions_list, rotation=45, ha='right')
        
        ax2 = ax1.twinx()
        ax2.bar(x + width/2, avg_confidences, width, color='orange', alpha=0.5, label='平均置信度')
        ax2.set_ylabel('平均置信度 (%)', color='tab:orange')
        ax2.tick_params(axis='y', labelcolor='tab:orange')
        ax2.set_ylim(0, 100)
        
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
        
        plt.title('情绪统计柱状图', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            return save_path
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        
        return buf

    def create_trend_chart(self, trend_data, save_path=None):
        if not trend_data or 'daily_data' not in trend_data:
            return None
        
        daily_data = trend_data['daily_data']
        
        if not daily_data:
            return None
        
        dates = sorted(daily_data.keys())
        
        emotion_values = {emotion: [] for emotion in self.emotion_order}
        
        for date in dates:
            day_data = daily_data[date]
            for emotion in self.emotion_order:
                emotion_values[emotion].append(day_data.get(emotion, 0))
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        for emotion in self.emotion_order:
            ax.plot(
                dates,
                emotion_values[emotion],
                marker='o',
                label=self.emotion_cn.get(emotion, emotion),
                color=self.colors.get(emotion, '#808080'),
                linewidth=2,
                markersize=6
            )
        
        ax.set_xlabel('日期')
        ax.set_ylabel('情绪出现次数')
        ax.set_title(f'情绪趋势分析图 ({trend_data["days_analyzed"]}天)', fontsize=14, fontweight='bold')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            return save_path
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        
        return buf

    def create_radar_chart(self, emotion_stats, save_path=None):
        if not emotion_stats or 'statistics' not in emotion_stats:
            return None
        
        stats = emotion_stats['statistics']
        
        categories = [self.emotion_cn.get(e, e) for e in self.emotion_order]
        N = len(categories)
        
        values = []
        for emotion in self.emotion_order:
            if emotion in stats:
                values.append(stats[emotion].get('percentage', 0))
            else:
                values.append(0)
        
        values += values[:1]
        categories += categories[:1]
        
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={'projection': 'polar'})
        
        ax.fill(angles, values, 'b', alpha=0.1)
        ax.plot(angles, values, 'b', linewidth=2)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories[:-1], fontsize=12)
        ax.set_ylim(0, 100)
        
        ax.set_title('情绪雷达图', fontsize=14, fontweight='bold', pad=20)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            return save_path
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        
        return buf

    def create_confidence_distribution(self, emotion_records, save_path=None):
        if not emotion_records:
            return None
        
        confidences = []
        emotions = []
        
        for record in emotion_records:
            confidences.append(record.get('confidence', 0))
            emotions.append(record.get('emotion', 'neutral'))
        
        if not confidences:
            return None
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        ax1 = axes[0]
        ax1.hist(confidences, bins=10, edgecolor='black', alpha=0.7, color='steelblue')
        ax1.set_xlabel('置信度 (%)')
        ax1.set_ylabel('频数')
        ax1.set_title('置信度分布图')
        ax1.grid(True, alpha=0.3)
        
        ax2 = axes[1]
        emotion_confidences = {}
        for emotion, conf in zip(emotions, confidences):
            if emotion not in emotion_confidences:
                emotion_confidences[emotion] = []
            emotion_confidences[emotion].append(conf)
        
        boxplot_data = []
        boxplot_labels = []
        boxplot_colors = []
        
        for emotion in self.emotion_order:
            if emotion in emotion_confidences and len(emotion_confidences[emotion]) > 0:
                boxplot_data.append(emotion_confidences[emotion])
                boxplot_labels.append(self.emotion_cn.get(emotion, emotion))
                boxplot_colors.append(self.colors.get(emotion, '#808080'))
        
        if boxplot_data:
            bp = ax2.boxplot(boxplot_data, patch_artist=True)
            
            for patch, color in zip(bp['boxes'], boxplot_colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            ax2.set_xticklabels(boxplot_labels, rotation=45, ha='right')
            ax2.set_ylabel('置信度 (%)')
            ax2.set_title('各情绪置信度箱线图')
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            return save_path
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        
        return buf


class ReportGenerator:
    def __init__(self, visualizer=None):
        self.visualizer = visualizer or EmotionVisualizer()

    def generate_session_report(self, session_data, emotion_stats, output_path=None):
        report = {
            'title': '情绪会话分析报告',
            'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'session_info': {
                'session_id': session_data.get('id', 'Unknown'),
                'start_time': session_data.get('start_time'),
                'end_time': session_data.get('end_time'),
                'total_frames': session_data.get('total_frames', 0)
            },
            'statistics': emotion_stats,
            'dominant_emotion': self._find_dominant_emotion(emotion_stats),
            'recommendations': self._generate_recommendations(emotion_stats)
        }
        
        if output_path:
            import json
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        
        return report

    def _find_dominant_emotion(self, emotion_stats):
        if not emotion_stats or 'statistics' not in emotion_stats:
            return None
        
        stats = emotion_stats['statistics']
        
        max_count = 0
        dominant = None
        
        for emotion, data in stats.items():
            if data['count'] > max_count:
                max_count = data['count']
                dominant = emotion
        
        return dominant

    def _generate_recommendations(self, emotion_stats):
        if not emotion_stats or 'statistics' not in emotion_stats:
            return []
        
        stats = emotion_stats['statistics']
        recommendations = []
        
        for emotion, data in stats.items():
            if emotion == 'angry' and data['percentage'] > 20:
                recommendations.append({
                    'emotion': emotion,
                    'type': 'warning',
                    'message': '检测到较多愤怒情绪，建议进行深呼吸或短暂休息。'
                })
            elif emotion == 'sad' and data['percentage'] > 30:
                recommendations.append({
                    'emotion': emotion,
                    'type': 'suggestion',
                    'message': '检测到较多悲伤情绪，建议与朋友交流或进行一些喜欢的活动。'
                })
            elif emotion == 'fear' and data['percentage'] > 20:
                recommendations.append({
                    'emotion': emotion,
                    'type': 'suggestion',
                    'message': '检测到较多恐惧情绪，建议尝试放松技巧如冥想或正念。'
                })
            elif emotion == 'happy' and data['percentage'] > 40:
                recommendations.append({
                    'emotion': emotion,
                    'type': 'positive',
                    'message': '很好！您的情绪状态积极，继续保持这种好心情！'
                })
        
        return recommendations

    def generate_trend_report(self, trend_data, output_path=None):
        report = {
            'title': '情绪趋势分析报告',
            'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'analysis_period': {
                'start_date': trend_data.get('start_date'),
                'end_date': trend_data.get('end_date'),
                'days_analyzed': trend_data.get('days_analyzed', 0)
            },
            'trends': self._analyze_trends(trend_data),
            'insights': self._generate_insights(trend_data)
        }
        
        if output_path:
            import json
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        
        return report

    def _analyze_trends(self, trend_data):
        daily_data = trend_data.get('daily_data', {})
        if not daily_data:
            return {}
        
        dates = sorted(daily_data.keys())
        emotion_trends = {}
        
        for emotion in ['angry', 'happy', 'sad', 'neutral']:
            values = []
            for date in dates:
                values.append(daily_data[date].get(emotion, 0))
            
            if len(values) >= 2:
                first_half = values[:len(values)//2]
                second_half = values[len(values)//2:]
                
                first_avg = sum(first_half) / len(first_half) if first_half else 0
                second_avg = sum(second_half) / len(second_half) if second_half else 0
                
                if second_avg > first_avg * 1.2:
                    trend = 'increasing'
                elif second_avg < first_avg * 0.8:
                    trend = 'decreasing'
                else:
                    trend = 'stable'
                
                emotion_trends[emotion] = {
                    'trend': trend,
                    'change_percent': ((second_avg - first_avg) / first_avg * 100) if first_avg > 0 else 0
                }
        
        return emotion_trends

    def _generate_insights(self, trend_data):
        trends = self._analyze_trends(trend_data)
        insights = []
        
        for emotion, data in trends.items():
            if data['trend'] == 'increasing':
                if emotion == 'happy':
                    insights.append(f'积极情绪呈上升趋势({data["change_percent"]:.1f}%)，继续保持！')
                elif emotion in ['angry', 'sad']:
                    insights.append(f'{EMOTION_CONFIG["emotion_cn"][emotion]}情绪呈上升趋势({data["change_percent"]:.1f}%)，建议关注情绪变化。')
            elif data['trend'] == 'decreasing':
                if emotion in ['angry', 'sad']:
                    insights.append(f'{EMOTION_CONFIG["emotion_cn"][emotion]}情绪呈下降趋势({data["change_percent"]:.1f}%)，情绪状态有所改善。')
        
        return insights

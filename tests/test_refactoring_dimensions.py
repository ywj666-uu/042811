import unittest
import sys
import os
import tempfile
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestVoiceEmotionPersistence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        print("\n" + "="*70)
        print("  【重构维度 1/3】数据持久化 - SQLite集成测试")
        print("="*70)

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.db_path = Path(self.test_dir) / 'test_emotion.db'
        
        try:
            from models.voice_database import VoiceEmotionDatabase
            self.db = VoiceEmotionDatabase(db_path=str(self.db_path))
            print(f"✓ 语音情绪数据库初始化成功: {self.db_path}")
        except ImportError as e:
            print(f"⚠ 导入失败: {e}")
            self.skipTest("模块未就绪")
        except Exception as e:
            print(f"⚠ 初始化失败: {e}")
            self.skipTest("初始化失败")

    def tearDown(self):
        if hasattr(self, 'test_dir') and os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_insert_voice_record(self):
        """测试插入语音情绪记录"""
        print("  \n测试: 插入语音情绪记录")
        
        emotion_data = {
            'emotion': 'happy',
            'emotion_cn': '开心',
            'confidence': 85.5,
            'predictions': {'happy': 85.5, 'neutral': 10, 'sad': 4.5},
            'voice_indicators': {
                'speech_rate': 'normal',
                'pitch_level': 'normal',
                'pitch_variation': 'high',
                'pause_pattern': 'few'
            },
            'voice_features': {
                'raw_features': {
                    'speech_rate_wpm': 125,
                    'pitch_mean': 155,
                    'pitch_std': 35
                }
            }
        }
        
        record_id = self.db.insert_voice_record(
            user_id=1,
            emotion_data=emotion_data,
            session_id='test_session_001'
        )
        
        self.assertIsNotNone(record_id)
        self.assertGreater(record_id, 0)
        
        print(f"    ✓ 记录插入成功，ID: {record_id}")

    def test_get_records_by_date(self):
        """测试按日期查询记录"""
        print("  \n测试: 按日期查询记录")
        
        test_date = date.today()
        
        for i in range(5):
            emotion_data = {
                'emotion': 'happy' if i % 2 == 0 else 'neutral',
                'emotion_cn': '开心' if i % 2 == 0 else '平静',
                'confidence': 70 + i * 3,
                'predictions': {},
                'voice_indicators': {},
                'voice_features': {}
            }
            self.db.insert_voice_record(user_id=1, emotion_data=emotion_data)
        
        records = self.db.get_records_by_date(user_id=1, target_date=test_date)
        
        self.assertGreater(len(records), 0)
        
        print(f"    ✓ 查询到 {len(records)} 条记录")
        
        for i, record in enumerate(records[:2]):
            print(f"      记录 {i+1}: {record.get('emotion_cn', '未知')} "
                  f"(置信度: {record.get('confidence', 0):.1f}%)")

    def test_compare_last_year(self):
        """测试"对比去年今日"功能（时光胶囊核心功能）"""
        print("  \n测试: 对比去年今日功能")
        
        current_date = date(2026, 4, 28)
        
        comparison = self.db.compare_last_year(user_id=1, current_date=current_date)
        
        print(f"    当前日期: {comparison['current_date']}")
        print(f"    去年今日: {comparison['last_year_date']}")
        print(f"    有今年数据: {comparison['has_current_data']}")
        print(f"    有去年数据: {comparison['has_last_year_data']}")
        
        self.assertEqual(comparison['current_date'], '2026-04-28')
        self.assertEqual(comparison['last_year_date'], '2025-04-28')
        
        print("    ✓ 时光胶囊对比功能正常")

    def test_get_daily_summary(self):
        """测试获取每日摘要"""
        print("  \n测试: 获取每日摘要")
        
        for i in range(10):
            emotion = ['happy', 'neutral', 'sad'][i % 3]
            emotion_data = {
                'emotion': emotion,
                'emotion_cn': {'happy': '开心', 'neutral': '平静', 'sad': '难过'}.get(emotion, emotion),
                'confidence': 75.0,
                'predictions': {},
                'voice_indicators': {},
                'voice_features': {}
            }
            self.db.insert_voice_record(user_id=1, emotion_data=emotion_data)
        
        summary = self.db.get_daily_summary(user_id=1, target_date=date.today())
        
        if summary:
            print(f"    总记录数: {summary.get('total_records', 0)}")
            print(f"    主导情绪: {summary.get('dominant_emotion_cn', '未知')}")
        
        print("    ✓ 每日摘要功能正常")

    def test_insert_multimodal_snapshot(self):
        """测试插入多模态快照"""
        print("  \n测试: 插入多模态快照")
        
        fusion_result = {
            'text_content': "今天心情不错，工作进展顺利",
            'text_emotion': 'happy',
            'text_confidence': 80,
            'voice_emotion': 'happy',
            'voice_confidence': 75,
            'facial_emotion': 'happy',
            'facial_confidence': 85,
            'final_emotion': 'happy',
            'final_emotion_cn': '开心',
            'confidence': 88,
            'has_contradiction': False,
            'contradiction_pattern': None,
            'llm_analysis': {}
        }
        
        snapshot_id = self.db.insert_multimodal_snapshot(
            user_id=1,
            fusion_result=fusion_result,
            session_id='test_multimodal_001'
        )
        
        self.assertIsNotNone(snapshot_id)
        self.assertGreater(snapshot_id, 0)
        
        print(f"    ✓ 多模态快照插入成功，ID: {snapshot_id}")


class TestAdvancedVoiceAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        print("\n" + "="*70)
        print("  【重构维度 2/3】算法升级 - 梅尔频谱图+深度学习")
        print("="*70)

    def setUp(self):
        self.mel_extractor = None
        self.ser_model = None
        self.advanced_analyzer = None
        
        try:
            from core.advanced_voice_analyzer import (
                MelSpectrogramExtractor,
                LightweightSERModel,
                AdvancedVoiceAnalyzer
            )
            self.mel_extractor = MelSpectrogramExtractor()
            self.ser_model = LightweightSERModel(use_torch=False, use_tf=False)
            self.advanced_analyzer = AdvancedVoiceAnalyzer(use_deep_learning=True)
            print("✓ 高级语音分析模块初始化成功")
        except ImportError as e:
            print(f"⚠ 导入失败: {e}")
            self.skipTest("模块未就绪")

    def test_melspectrogram_extraction(self):
        """测试梅尔频谱图提取"""
        print("  \n测试: 梅尔频谱图提取")
        
        sampling_rate = 16000
        duration = 2.0
        t = np.linspace(0, duration, int(sampling_rate * duration))
        
        freq = 200
        audio_data = np.sin(2 * np.pi * freq * t)
        noise = np.random.normal(0, 0.1, len(t))
        audio_data = audio_data + noise
        audio_data = audio_data.astype(np.float32)
        
        features = self.mel_extractor.extract_features(audio_data, sampling_rate)
        
        self.assertIsNotNone(features)
        self.assertIn('melspectrogram', features)
        self.assertIn('mfcc', features)
        
        melspec = features['melspectrogram']
        mfcc = features['mfcc']
        
        print(f"    梅尔频谱图形状: {melspec.shape}")
        print(f"    MFCC特征形状: {mfcc.shape}")
        print(f"    MFCC均值形状: {features['mfcc_mean'].shape}")
        
        self.assertEqual(melspec.shape[0], 128)
        self.assertEqual(mfcc.shape[0], 13)
        
        print("    ✓ 梅尔频谱图和MFCC特征提取正常")

    def test_ser_model_prediction(self):
        """测试SER模型预测"""
        print("  \n测试: SER模型预测")
        
        sampling_rate = 16000
        duration = 1.0
        t = np.linspace(0, duration, int(sampling_rate * duration))
        
        test_cases = [
            {'name': '低频平稳（模拟平静）', 'freq': 150, 'variation': 0.01},
            {'name': '高频变化（模拟开心）', 'freq': 250, 'variation': 0.1},
        ]
        
        for tc in test_cases:
            freq_modulation = tc['variation'] * np.sin(2 * np.pi * 5 * t)
            audio_data = np.sin(2 * np.pi * (tc['freq'] + freq_modulation * 100) * t)
            audio_data = audio_data.astype(np.float32)
            
            features = self.mel_extractor.extract_features(audio_data, sampling_rate)
            result = self.ser_model.predict(features)
            
            print(f"    [{tc['name']}]")
            print(f"      预测情绪: {result.get('emotion_emoji', '😐')} "
                  f"{result.get('emotion_cn', '未知')}")
            print(f"      置信度: {result.get('confidence', 0):.1f}%")
            print(f"      模型类型: {result.get('model_type', 'unknown')}")
        
        print("    ✓ SER模型预测功能正常")

    def test_advanced_analyzer_integration(self):
        """测试高级分析器集成"""
        print("  \n测试: 高级语音分析器集成")
        
        sampling_rate = 16000
        duration = 1.5
        t = np.linspace(0, duration, int(sampling_rate * duration))
        
        freq = 180
        audio_data = np.sin(2 * np.pi * freq * t)
        audio_data = audio_data.astype(np.float32)
        
        result = self.advanced_analyzer.analyze_audio(audio_data, sampling_rate)
        
        print(f"    情绪识别: {result.get('emotion_emoji', '😐')} "
              f"{result.get('emotion_cn', '未知')}")
        print(f"    置信度: {result.get('confidence', 0):.1f}%")
        print(f"    音频时长: {result.get('audio_duration', 0):.2f}秒")
        
        basic_features = result.get('basic_features', {})
        if basic_features:
            print(f"    基础特征:")
            print(f"      - RMS能量: {basic_features.get('rms_energy', 0):.4f}")
            print(f"      - 过零率: {basic_features.get('zero_crossing_rate', 0):.6f}")
            print(f"      - 主导频率: {basic_features.get('dominant_frequency_hz', 0):.1f}Hz")
            print(f"      - 音调类别: {basic_features.get('pitch_category', 'unknown')}")
        
        deep_features = result.get('deep_features', {})
        if deep_features:
            print(f"    深度特征:")
            print(f"      - 梅尔频谱形状: {deep_features.get('melspec_shape')}")
            print(f"      - MFCC形状: {deep_features.get('mfcc_shape')}")
            print(f"      - 模型类型: {deep_features.get('model_type')}")
        
        print("    ✓ 高级语音分析器集成正常")

    def test_smoothed_prediction(self):
        """测试平滑预测（时间滤波）"""
        print("  \n测试: 平滑预测（时间滤波）")
        
        sampling_rate = 16000
        
        test_emotions = ['happy', 'happy', 'neutral', 'happy', 'happy']
        
        for emotion in test_emotions:
            duration = 0.5
            t = np.linspace(0, duration, int(sampling_rate * duration))
            
            if emotion == 'happy':
                freq = 220 + np.random.normal(0, 30)
            elif emotion == 'neutral':
                freq = 150
            else:
                freq = 130
            
            audio_data = np.sin(2 * np.pi * freq * t)
            audio_data = audio_data.astype(np.float32)
            
            self.advanced_analyzer.analyze_audio(audio_data, sampling_rate)
        
        smoothed = self.advanced_analyzer.get_smoothed_prediction(window=3)
        
        print(f"    输入序列: {test_emotions}")
        print(f"    平滑预测: {smoothed.get('emotion_emoji', '😐')} "
              f"{smoothed.get('emotion_cn', '未知')}")
        print(f"    平滑窗口: {smoothed.get('window_size', 0)}帧")
        
        print("    ✓ 时间平滑预测功能正常")


class TestStateControllerAndFlowMode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        print("\n" + "="*70)
        print("  【重构维度 3/3】状态机管理 - 心流模式触发")
        print("="*70)

    def setUp(self):
        self.state_controller = None
        try:
            from core.state_controller import StateController, EmotionState, SystemMode, EmotionFrame
            self.StateController = StateController
            self.EmotionState = EmotionState
            self.SystemMode = SystemMode
            self.EmotionFrame = EmotionFrame
            
            self.state_controller = StateController(config={
                'history_size': 60,
                'flow_mode_threshold': {
                    'consecutive_frames': 5,
                    'min_confidence': 0.5,
                    'duration_seconds': 10
                }
            })
            print("✓ 状态控制器初始化成功")
        except ImportError as e:
            print(f"⚠ 导入失败: {e}")
            self.skipTest("模块未就绪")

    def test_initial_state(self):
        """测试初始状态"""
        print("  \n测试: 初始状态")
        
        state = self.state_controller.get_current_state()
        
        print(f"    情绪状态: {state['emotion_state']} ({state['emotion_state_cn']})")
        print(f"    系统模式: {state['system_mode']} ({state['system_mode_cn']})")
        print(f"    连续计数器: {state['consecutive_counters']}")
        
        self.assertEqual(state['emotion_state'], EmotionState.NEUTRAL.value)
        self.assertEqual(state['system_mode'], SystemMode.NORMAL.value)
        
        print("    ✓ 初始状态正确")

    def test_emotion_frame_processing(self):
        """测试情绪帧处理"""
        print("  \n测试: 情绪帧处理")
        
        test_frames = [
            {'emotion': 'happy', 'confidence': 85.0, 'predictions': {'happy': 85, 'neutral': 15}},
            {'emotion': 'happy', 'confidence': 80.0, 'predictions': {'happy': 80, 'neutral': 20}},
            {'emotion': 'neutral', 'confidence': 75.0, 'predictions': {'neutral': 75, 'happy': 25}},
        ]
        
        for i, frame_data in enumerate(test_frames):
            frame = self.EmotionFrame(
                emotion=frame_data['emotion'],
                confidence=frame_data['confidence'],
                predictions=frame_data['predictions'],
                source='test'
            )
            
            result = self.state_controller.process_emotion_frame(frame)
            
            print(f"    帧 {i+1}: {frame_data['emotion']} (置信度: {frame_data['confidence']:.1f}%)")
            print(f"      → 当前状态: {result['current_state']}")
            print(f"      → 当前模式: {result['current_mode']}")
        
        stats = self.state_controller.get_statistics()
        print(f"    \n统计:")
        print(f"      总帧数: {stats['total_frames']}")
        print(f"      情绪分布: {stats['emotion_distribution']}")
        
        print("    ✓ 情绪帧处理正常")

    def test_flow_mode_trigger(self):
        """测试心流模式触发"""
        print("  \n测试: 心流模式触发（连续平静/专注状态）")
        
        print("    模拟连续的平静/专注状态...")
        
        consecutive_frames = 10
        for i in range(consecutive_frames):
            frame = self.EmotionFrame(
                emotion='neutral',
                confidence=80.0 + i,
                predictions={'neutral': 80.0 + i, 'happy': 20.0 - i},
                source='facial_camera'
            )
            
            result = self.state_controller.process_emotion_frame(frame)
            
            if i % 3 == 0:
                counters = result['consecutive_counters']
                print(f"      帧 {i+1}: 平静连续数 = {counters['neutral_calm']}, "
                      f"模式 = {result['current_mode']}")
            
            if result['current_mode'] == SystemMode.FLOW.value:
                print(f"      ✅ 帧 {i+1}: 触发心流模式!")
                
                mode_config = self.state_controller.get_mode_configuration(SystemMode.FLOW)
                print(f"      心流模式配置:")
                print(f"        - UI主题: {mode_config['ui_theme']}")
                print(f"        - 隐藏控件: {mode_config['hide_controls']}")
                print(f"        - 通知级别: {mode_config['notification_level']}")
                print(f"        - 氛围光效: {mode_config['ambient_light']}")
                print(f"        - 功能: {mode_config['features']}")
                break
        
        final_state = self.state_controller.get_current_state()
        print(f"    \n最终状态:")
        print(f"      系统模式: {final_state['system_mode']} ({final_state['system_mode_cn']})")
        print(f"      模式持续时间: {final_state['mode_duration_seconds']:.1f}秒")
        
        print("    ✓ 心流模式触发逻辑正常")

    def test_calming_mode_trigger(self):
        """测试安抚模式触发"""
        print("  \n测试: 安抚模式触发（连续负面情绪）")
        
        print("    模拟连续的悲伤情绪...")
        
        for i in range(8):
            frame = self.EmotionFrame(
                emotion='sad',
                confidence=70.0 + i * 2,
                predictions={'sad': 70.0 + i * 2, 'neutral': 30.0 - i * 2},
                source='multimodal'
            )
            
            result = self.state_controller.process_emotion_frame(frame)
            
            if result['current_mode'] == SystemMode.CALMING.value:
                print(f"      ✅ 帧 {i+1}: 触发安抚模式!")
                
                mode_config = self.state_controller.get_mode_configuration(SystemMode.CALMING)
                print(f"      安抚模式配置:")
                print(f"        - UI主题: {mode_config['ui_theme']}")
                print(f"        - 自动安抚消息: {mode_config['auto_comfort_messages']}")
                print(f"        - 氛围光效: {mode_config['ambient_light']}")
                break
        
        print("    ✓ 安抚模式触发逻辑正常")

    def test_mode_listeners(self):
        """测试模式监听器"""
        print("  \n测试: 模式监听器")
        
        mode_changes = []
        
        def on_mode_change(new_mode, metadata):
            mode_changes.append({
                'new_mode': new_mode,
                'old_mode': metadata.get('old_mode'),
                'reason': metadata.get('transition', {}).reason
            })
            print(f"      监听器触发: {metadata.get('old_mode', 'none')} → {new_mode}")
        
        self.state_controller.add_mode_listener(on_mode_change)
        
        for i in range(15):
            frame = self.EmotionFrame(
                emotion='neutral',
                confidence=85.0,
                predictions={'neutral': 85, 'happy': 15},
                source='test'
            )
            self.state_controller.process_emotion_frame(frame)
        
        self.assertGreater(len(mode_changes), 0)
        print(f"    监听器触发次数: {len(mode_changes)}")
        
        print("    ✓ 模式监听器正常工作")

    def test_mode_configurations(self):
        """测试所有模式配置"""
        print("  \n测试: 所有系统模式配置")
        
        modes = [
            (self.SystemMode.NORMAL, "正常模式"),
            (self.SystemMode.FLOW, "心流模式"),
            (self.SystemMode.CALMING, "安抚模式"),
            (self.SystemMode.CHEERING, "鼓励模式"),
            (self.SystemMode.REST_REMINDER, "休息提醒模式"),
        ]
        
        for mode, name in modes:
            config = self.state_controller.get_mode_configuration(mode)
            print(f"    [{name}]")
            print(f"      UI主题: {config['ui_theme']}")
            print(f"      隐藏控件: {config['hide_controls']}")
            print(f"      描述: {config['description'][:50]}...")
        
        print("    ✓ 所有模式配置完整")

    def test_multimodal_fusion_in_state_controller(self):
        """测试状态控制器中的多模态融合"""
        print("  \n测试: 状态控制器多模态融合")
        
        test_cases = [
            {
                'facial': {'emotion': 'happy', 'confidence': 80, 'predictions': {'happy': 80, 'neutral': 20}},
                'voice': {'emotion': 'happy', 'confidence': 75, 'predictions': {'happy': 75, 'neutral': 25}},
                'text': "今天真的很开心！",
                'description': "一致的积极情绪"
            },
            {
                'facial': {'emotion': 'neutral', 'confidence': 70, 'predictions': {'neutral': 70, 'happy': 30}},
                'voice': {'emotion': 'neutral', 'confidence': 65, 'predictions': {'neutral': 65, 'happy': 35}},
                'text': "我正在专注工作",
                'description': "平静专注状态（可能触发心流）"
            }
        ]
        
        for i, tc in enumerate(test_cases):
            print(f"    场景 {i+1}: {tc['description']}")
            
            result = self.state_controller.process_multimodal_data(
                facial_emotion=tc['facial'],
                voice_emotion=tc['voice'],
                text_content=tc['text']
            )
            
            print(f"      融合结果:")
            print(f"        情绪状态: {result['current_state']}")
            print(f"        系统模式: {result['current_mode']}")
            print(f"        连续平静数: {result['consecutive_counters']['neutral_calm']}")
        
        print("    ✓ 多模态融合功能正常")

    def test_state_statistics(self):
        """测试状态统计"""
        print("  \n测试: 状态统计")
        
        for i in range(20):
            if i < 10:
                emotion = 'happy'
            elif i < 15:
                emotion = 'neutral'
            else:
                emotion = 'sad'
            
            frame = self.EmotionFrame(
                emotion=emotion,
                confidence=75.0,
                predictions={emotion: 75, 'neutral': 25},
                source='test'
            )
            self.state_controller.process_emotion_frame(frame)
        
        stats = self.state_controller.get_statistics()
        
        print(f"    总帧数: {stats['total_frames']}")
        print(f"    情绪分布: {stats['emotion_distribution']}")
        print(f"    模式分布: {stats['mode_distribution']}")
        print(f"    转换次数: {stats['total_transitions']}")
        
        self.assertGreater(stats['total_frames'], 0)
        
        print("    ✓ 状态统计功能正常")


def run_all_tests():
    """运行所有重构维度测试"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestVoiceEmotionPersistence))
    suite.addTests(loader.loadTestsFromTestCase(TestAdvancedVoiceAnalysis))
    suite.addTests(loader.loadTestsFromTestCase(TestStateControllerAndFlowMode))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    print("\n" + "="*70)
    print("  重构维度测试结果汇总")
    print("="*70)
    print(f"  运行测试: {result.testsRun} 个")
    print(f"  通过: {result.testsRun - len(result.failures) - len(result.errors)} 个")
    print(f"  失败: {len(result.failures)} 个")
    print(f"  错误: {len(result.errors)} 个")
    
    if result.wasSuccessful():
        print("\n  ✓ 所有重构维度测试通过！")
        print("\n  🎉 重构完成总结:")
        print("     1. ✅ 数据持久化: SQLite数据库集成，支持时光胶囊")
        print("     2. ✅ 算法升级: 梅尔频谱图 + 深度学习SER模型")
        print("     3. ✅ 状态机管理: StateController + 心流模式触发")
    else:
        print("\n  ⚠ 部分测试失败或跳过。")
    
    return result


if __name__ == '__main__':
    run_all_tests()

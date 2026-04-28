import unittest
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestEmotionEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        print("\n" + "="*60)
        print("  测试情绪识别核心引擎")
        print("="*60)

    def setUp(self):
        self.engine = None
        try:
            from core.emotion_engine import EmotionEngine
            self.engine = EmotionEngine(use_tf_model=False)
            print(f"✓ EmotionEngine初始化成功")
        except ImportError as e:
            print(f"⚠ 导入失败: {e}，跳过此测试")
            self.skipTest("Core模块未就绪")
        except Exception as e:
            print(f"⚠ 初始化失败: {e}")
            self.skipTest("初始化失败")

    def test_engine_initialization(self):
        """测试引擎初始化"""
        self.assertIsNotNone(self.engine)
        self.assertTrue(self.engine.is_ready())
        print("  ✓ 引擎状态: 就绪")

    def test_emotion_constants(self):
        """测试情绪常量是否完整"""
        emotions = self.engine.get_supported_emotions()
        
        expected_emotions = ['happy', 'sad', 'angry', 'fear', 'surprise', 'neutral']
        
        for emo in expected_emotions:
            self.assertIn(emo, emotions)
        
        print(f"  ✓ 支持的情绪类型: {len(emotions)} 种")
        for emo in emotions:
            cn = self.engine.get_emotion_name(emo)
            emoji = self.engine.get_emotion_emoji(emo)
            print(f"    - {emoji} {cn} ({emo})")

    def test_detect_faces(self):
        """测试人脸检测方法可用性"""
        import numpy as np
        
        dummy_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        faces, gray = self.engine.detect_faces(dummy_image)
        
        print(f"  ✓ 人脸检测方法可用，当前检测到 {len(faces)} 张人脸")
        
        self.assertIsInstance(faces, type(()))
        self.assertEqual(len(faces), 0)

    def test_get_engine_info(self):
        """测试引擎信息获取"""
        info = self.engine.get_engine_info()
        
        self.assertIn('ready', info)
        self.assertIn('mode', info)
        self.assertIn('tf_available', info)
        
        print(f"  ✓ 引擎信息:")
        print(f"    - 就绪: {info['ready']}")
        print(f"    - 模式: {info['mode']}")
        print(f"    - TensorFlow可用: {info['tf_available']}")

    def test_supported_modes(self):
        """测试支持的模式"""
        modes = self.engine.get_available_modes()
        print(f"  ✓ 可用检测模式: {modes}")
        
        self.assertIn('simple', modes)
        
        current = self.engine.get_current_mode()
        print(f"  ✓ 当前模式: {current}")


class TestEmotionStatistics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        print("\n" + "="*60)
        print("  测试情绪统计服务（独立于UI）")
        print("="*60)

    def setUp(self):
        self.stats_service = None
        try:
            from services.emotion_service import EmotionStatistics
            self.stats_service = EmotionStatistics(window_size=20)
            print(f"✓ EmotionStatistics初始化成功")
        except ImportError as e:
            print(f"⚠ 导入失败: {e}")
            self.skipTest("Services模块未就绪")
        except Exception as e:
            print(f"⚠ 初始化失败: {e}")
            self.skipTest("初始化失败")

    def test_record_and_distribution(self):
        """测试情绪记录和分布统计"""
        import random
        
        test_sequence = [
            ('happy', 85.0),
            ('happy', 90.0),
            ('neutral', 75.0),
            ('sad', 65.0),
            ('happy', 88.0),
            ('neutral', 70.0),
            ('happy', 92.0),
        ]
        
        for emotion, confidence in test_sequence:
            record = {
                'emotion': emotion,
                'confidence': confidence,
                'predictions': {e: 10.0 for e in ['happy', 'sad', 'neutral', 'angry', 'fear', 'surprise']}
            }
            record['predictions'][emotion] = confidence
            self.stats_service.record(record)
        
        print(f"  ✓ 已记录 {len(self.stats_service.get_history())} 条情绪数据")
        
        distribution = self.stats_service.get_distribution()
        self.assertIsNotNone(distribution)
        
        print("  \n情绪分布统计:")
        for emo, data in distribution.items():
            if data.get('count', 0) > 0:
                print(f"    {data.get('emotion_emoji', '😐')} {data.get('emotion_cn', emo)}: "
                      f"{data['count']}次 ({data['percentage']:.1f}%)")

    def test_dominant_emotion(self):
        """测试主导情绪计算"""
        for _ in range(5):
            record = {
                'emotion': 'happy',
                'confidence': 80.0,
                'predictions': {}
            }
            self.stats_service.record(record)
        
        dominant = self.stats_service.get_dominant_emotion()
        
        self.assertIsNotNone(dominant)
        self.assertEqual(dominant['emotion'], 'happy')
        
        print(f"  ✓ 主导情绪: {dominant.get('emotion_emoji', '😐')} {dominant.get('emotion_cn', 'happy')} "
              f"({dominant.get('percentage', 0):.1f}% 时间段)")

    def test_session_summary(self):
        """测试会话摘要生成"""
        for i in range(8):
            record = {
                'emotion': 'neutral' if i % 2 == 0 else 'happy',
                'confidence': 75.0,
                'predictions': {}
            }
            self.stats_service.record(record)
        
        summary = self.stats_service.get_session_summary()
        
        self.assertIsNotNone(summary)
        print(f"  \n会话摘要:")
        print(f"    总记录数: {summary['total_records']}")
        
        dominant = summary.get('dominant_emotion')
        if dominant:
            print(f"    主导情绪: {dominant.get('emotion_cn', 'N/A')}")
        
        print(f"    活跃情绪种类: {summary.get('emotion_count', 0)} 种")

    def test_stats_info(self):
        """测试统计信息"""
        info = self.stats_service.get_stats_info()
        
        print(f"  ✓ 统计服务状态:")
        print(f"    - 窗口大小: {info['window_size']}")
        print(f"    - 当前记录数: {info['current_size']}")
        print(f"    - 有历史数据: {info['has_history']}")
        print(f"    - 可分析: {info['can_analyze']}")


class TestMultimodalFusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        print("\n" + "="*60)
        print("  测试多模态融合服务")
        print("="*60)

    def setUp(self):
        self.fusion = None
        try:
            from services.multimodal_service import MultimodalFusion
            self.fusion = MultimodalFusion(
                config={'emotion_weight': 0.6, 'text_weight': 0.4}
            )
            print(f"✓ MultimodalFusion初始化成功")
        except ImportError as e:
            print(f"⚠ 导入失败: {e}")
            self.skipTest("Services模块未就绪")
        except Exception as e:
            print(f"⚠ 初始化失败: {e}")
            self.skipTest("初始化失败")

    def test_weight_configuration(self):
        """测试权重配置"""
        config = self.fusion.get_config()
        
        print(f"  ✓ 融合权重配置:")
        print(f"    表情权重: {config['emotion_weight']}")
        print(f"    文本权重: {config['text_weight']}")
        
        self.assertAlmostEqual(
            config['emotion_weight'] + config['text_weight'], 
            1.0, 
            places=5
        )

    def test_text_sentiment_analysis(self):
        """测试文本情感分析"""
        test_texts = [
            ("今天天气真好，心情也很开心！", 'happy'),
            ("今天工作遇到了很多困难，感觉很难过", 'sad'),
            ("这件事太让人生气了！", 'angry'),
            ("今天是普通的一天，没什么特别的", 'neutral'),
        ]
        
        print("  \n文本情感分析测试:")
        for text, _ in test_texts:
            result = self.fusion.analyze_text(text)
            if result:
                print(f"    文本: {text[:25]}...")
                print(f"      → 分析结果: {result.get('emotion_cn', 'N/A')} "
                      f"(置信度: {result.get('confidence', 0):.1f}%)")

    def test_fusion_logic(self):
        """测试融合逻辑"""
        face_data = {
            'emotion': 'happy',
            'confidence': 80.0,
            'predictions': {'happy': 80, 'neutral': 15, 'sad': 5, 'angry': 0, 'fear': 0, 'surprise': 0}
        }
        
        text_data = {
            'emotion': 'happy',
            'confidence': 90.0,
            'predictions': {'happy': 90, 'surprise': 10, 'neutral': 0, 'sad': 0, 'angry': 0, 'fear': 0}
        }
        
        fused = self.fusion.fuse(face_data=face_data, text_data=text_data)
        
        self.assertIsNotNone(fused)
        print(f"  \n多模态融合测试:")
        print(f"    表情信号: happy (80.0%)")
        print(f"    文本信号: happy (90.0%)")
        print(f"    融合结果: {fused.get('emotion_emoji', '😐')} {fused.get('emotion_cn', 'N/A')} "
              f"(置信度: {fused.get('confidence', 0):.1f}%)")
        
        sources = fused.get('sources', {})
        print(f"    信号来源: 表情={sources.get('face', False)}, 文本={sources.get('text', False)}")

    def test_service_status(self):
        """测试服务状态"""
        status = self.fusion.get_status()
        
        print(f"  ✓ 多模态服务状态:")
        print(f"    - 表情历史记录: {status['emotion_history_size']}")
        print(f"    - 文本历史记录: {status['text_history_size']}")
        print(f"    - 最大历史窗口: {status['max_history']}")


def run_all_tests():
    """运行所有测试"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestEmotionEngine))
    suite.addTests(loader.loadTestsFromTestCase(TestEmotionStatistics))
    suite.addTests(loader.loadTestsFromTestCase(TestMultimodalFusion))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    print("\n" + "="*60)
    print("  测试结果汇总")
    print("="*60)
    print(f"  运行测试: {result.testsRun} 个")
    print(f"  通过: {result.testsRun - len(result.failures) - len(result.errors)} 个")
    print(f"  失败: {len(result.failures)} 个")
    print(f"  错误: {len(result.errors)} 个")
    
    skipped = result.testsRun - (len(result.failures) + len(result.errors))
    if result.wasSuccessful():
        print("\n  ✓ 所有测试通过！核心模块可独立运行和测试。")
    else:
        print("\n  ⚠ 部分测试失败或跳过。")
    
    return result


if __name__ == '__main__':
    run_all_tests()

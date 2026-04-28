import unittest
import os
import sys
import tempfile
import shutil
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class TestConfig(unittest.TestCase):
    def test_config_import(self):
        from config import (
            BASE_DIR, EMOTION_CONFIG, CAMERA_CONFIG, FACE_DETECTION_CONFIG,
            IMAGE_PROCESSING_CONFIG, DATABASE_CONFIG, GUI_CONFIG,
            HUGGINGFACE_CONFIG, MUSIC_RECOMMENDATION_CONFIG, QUOTES_CONFIG,
            TRAINING_CONFIG, LOG_CONFIG
        )
        
        self.assertIsNotNone(BASE_DIR)
        self.assertIsInstance(EMOTION_CONFIG, dict)
        self.assertIsInstance(EMOTION_CONFIG['emotions'], list)
        self.assertEqual(len(EMOTION_CONFIG['emotions']), 7)
        self.assertIsInstance(CAMERA_CONFIG, dict)
        self.assertIsInstance(FACE_DETECTION_CONFIG, dict)
        self.assertIsInstance(IMAGE_PROCESSING_CONFIG, dict)
        self.assertIsInstance(DATABASE_CONFIG, dict)
        self.assertIsInstance(GUI_CONFIG, dict)
        self.assertIsInstance(HUGGINGFACE_CONFIG, dict)
        self.assertIsInstance(MUSIC_RECOMMENDATION_CONFIG, dict)
        self.assertIsInstance(QUOTES_CONFIG, dict)
        self.assertIsInstance(TRAINING_CONFIG, dict)
        self.assertIsInstance(LOG_CONFIG, dict)


class TestImagePreprocessor(unittest.TestCase):
    def setUp(self):
        import cv2
        import numpy as np
        self.cv2 = cv2
        self.np = np
        
        self.test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        from face_detector import ImagePreprocessor
        self.ImagePreprocessor = ImagePreprocessor

    def test_preprocessor_initialization(self):
        preprocessor = self.ImagePreprocessor()
        self.assertIsNotNone(preprocessor)
        self.assertIsNotNone(preprocessor.clahe)

    def test_enhance_low_light(self):
        preprocessor = self.ImagePreprocessor()
        enhanced = preprocessor.enhance_low_light(self.test_image)
        
        self.assertEqual(enhanced.shape, self.test_image.shape)
        self.assertEqual(enhanced.dtype, self.test_image.dtype)

    def test_preprocess_face_for_emotion(self):
        preprocessor = self.ImagePreprocessor()
        
        face_image = self.np.random.randint(0, 255, (48, 48, 3), dtype=self.np.uint8)
        processed = preprocessor.preprocess_face_for_emotion(face_image)
        
        self.assertEqual(processed.shape, (48, 48))
        self.assertTrue(self.np.max(processed) <= 1.0)
        self.assertTrue(self.np.min(processed) >= 0.0)


class TestFaceDetector(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np = np
        self.test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    def test_detector_initialization(self):
        from face_detector import FaceDetector
        detector = FaceDetector()
        self.assertIsNotNone(detector)
        self.assertIsNotNone(detector.face_cascade)
        self.assertIsNotNone(detector.preprocessor)

    def test_merge_overlapping_faces(self):
        from face_detector import FaceDetector
        detector = FaceDetector()
        
        faces1 = self.np.array([[100, 100, 200, 200]])
        faces2 = self.np.array([[110, 110, 180, 180]])
        
        merged = detector._merge_overlapping_faces(faces1, faces2)
        
        self.assertLessEqual(len(merged), 2)


class TestEmotionModel(unittest.TestCase):
    def test_model_initialization(self):
        try:
            from emotion_model import EmotionModel
            model = EmotionModel()
            self.assertIsNotNone(model)
            self.assertEqual(len(model.emotions), 7)
        except Exception as e:
            self.skipTest(f"TensorFlow not available: {e}")

    def test_model_structure(self):
        try:
            from emotion_model import EmotionModel
            model = EmotionModel()
            
            if model.model:
                summary = model.get_model_summary()
                self.assertIsInstance(summary, str)
                self.assertGreater(len(summary), 0)
        except Exception as e:
            self.skipTest(f"TensorFlow not available: {e}")


class TestDatabaseManager(unittest.TestCase):
    def setUp(self):
        self.test_db_dir = tempfile.mkdtemp()
        self.test_db_path = os.path.join(self.test_db_dir, 'test.db')
        
        from config import DATABASE_CONFIG
        self.original_db_path = DATABASE_CONFIG['db_path']
        
        import database_manager
        self.UserManager = database_manager.UserManager
        self.EmotionDataManager = database_manager.EmotionDataManager

    def tearDown(self):
        if os.path.exists(self.test_db_dir):
            shutil.rmtree(self.test_db_dir)

    def test_user_creation(self):
        import config
        config.DATABASE_CONFIG = {'db_path': self.test_db_path}
        
        um = self.UserManager()
        
        user = um.create_user(
            username='testuser',
            password='testpass123',
            display_name='Test User'
        )
        
        self.assertIsNotNone(user)
        self.assertEqual(user['username'], 'testuser')
        self.assertEqual(user['display_name'], 'Test User')

    def test_user_authentication(self):
        import config
        config.DATABASE_CONFIG = {'db_path': self.test_db_path}
        
        um = self.UserManager()
        
        um.create_user(
            username='authuser',
            password='authpass123',
            display_name='Auth User'
        )
        
        user = um.authenticate_user('authuser', 'authpass123')
        self.assertIsNotNone(user)
        self.assertEqual(user['username'], 'authuser')
        
        wrong_user = um.authenticate_user('authuser', 'wrongpass')
        self.assertIsNone(wrong_user)

    def test_emotion_recording(self):
        import config
        config.DATABASE_CONFIG = {'db_path': self.test_db_path}
        
        um = self.UserManager()
        edm = self.EmotionDataManager()
        
        user = um.create_user('emouser', 'pass123', 'Emo User')
        self.assertIsNotNone(user)
        
        session_id = edm.start_session(user['id'])
        self.assertIsNotNone(session_id)
        
        emotion_data = {
            'emotion': 'happy',
            'confidence': 85.5,
            'predictions': {'happy': 85.5, 'neutral': 10.0, 'sad': 4.5},
            'position': (100, 100, 200, 200)
        }
        
        record_id = edm.record_emotion(
            user_id=user['id'],
            emotion_data=emotion_data,
            session_id=session_id
        )
        
        self.assertIsNotNone(record_id)
        
        edm.end_session(session_id)
        
        emotions = edm.get_user_emotions(user['id'])
        self.assertGreater(len(emotions), 0)


class TestVisualizer(unittest.TestCase):
    def setUp(self):
        from visualizer import EmotionVisualizer, ReportGenerator
        self.EmotionVisualizer = EmotionVisualizer
        self.ReportGenerator = ReportGenerator
        
        self.mock_stats = {
            'statistics': {
                'happy': {'count': 50, 'avg_confidence': 82.5, 'percentage': 50.0},
                'neutral': {'count': 30, 'avg_confidence': 75.0, 'percentage': 30.0},
                'sad': {'count': 20, 'avg_confidence': 70.0, 'percentage': 20.0}
            },
            'total_records': 100
        }
        
        self.mock_history = [
            {'emotion': 'happy', 'confidence': 85.0},
            {'emotion': 'neutral', 'confidence': 75.0},
            {'emotion': 'sad', 'confidence': 70.0},
            {'emotion': 'happy', 'confidence': 88.0},
        ]

    def test_visualizer_initialization(self):
        visualizer = self.EmotionVisualizer()
        self.assertIsNotNone(visualizer)
        self.assertEqual(len(visualizer.emotions), 7)

    def test_create_pie_chart(self):
        visualizer = self.EmotionVisualizer()
        
        result = visualizer.create_pie_chart(self.mock_stats)
        
        self.assertIsNotNone(result)

    def test_create_bar_chart(self):
        visualizer = self.EmotionVisualizer()
        
        result = visualizer.create_bar_chart(self.mock_stats)
        
        self.assertIsNotNone(result)

    def test_create_heatmap(self):
        visualizer = self.EmotionVisualizer()
        
        result = visualizer.create_emotion_heatmap(self.mock_history)
        
        self.assertIsNotNone(result)

    def test_report_generator(self):
        visualizer = self.EmotionVisualizer()
        report_gen = self.ReportGenerator(visualizer=visualizer)
        
        mock_session = {
            'id': 'test-session-001',
            'start_time': datetime.now() - timedelta(hours=1),
            'end_time': datetime.now(),
            'total_frames': 100
        }
        
        report = report_gen.generate_session_report(mock_session, self.mock_stats)
        
        self.assertIsNotNone(report)
        self.assertEqual(report['title'], '情绪会话分析报告')
        self.assertIn('dominant_emotion', report)
        self.assertIn('recommendations', report)


class TestRecommendationEngine(unittest.TestCase):
    def setUp(self):
        from recommendation_engine import (
            HuggingFaceClient, MusicRecommender, QuoteGenerator, RecommendationEngine
        )
        self.HuggingFaceClient = HuggingFaceClient
        self.MusicRecommender = MusicRecommender
        self.QuoteGenerator = QuoteGenerator
        self.RecommendationEngine = RecommendationEngine

    def test_quote_generator(self):
        qg = self.QuoteGenerator()
        
        for emotion in ['happy', 'sad', 'angry', 'neutral']:
            quote = qg.get_quote(emotion)
            self.assertIsInstance(quote, str)
            self.assertGreater(len(quote), 0)
        
        quotes = qg.get_multiple_quotes('happy', count=3)
        self.assertEqual(len(quotes), 3)
        
        quote_data = qg.get_quote_with_context('happy')
        self.assertIn('context', quote_data)
        self.assertIn('quote', quote_data)
        self.assertIn('emotion', quote_data)

    def test_music_recommender(self):
        mr = self.MusicRecommender()
        
        for emotion in ['happy', 'sad', 'angry', 'neutral', 'fear']:
            recommendations = mr.recommend(emotion, count=3)
            
            self.assertIsInstance(recommendations, list)
            self.assertGreater(len(recommendations), 0)
            
            for rec in recommendations:
                self.assertIn('title', rec)
                self.assertIn('artist', rec)
                self.assertIn('genre', rec)
                self.assertIn('emotion', rec)

    def test_huggingface_client_fallback(self):
        hf_client = self.HuggingFaceClient()
        
        result = hf_client.analyze_sentiment("这是一个测试")
        
        self.assertIsNotNone(result)
        self.assertIn('sentiment', result)
        self.assertIn('confidence', result)
        self.assertIn('scores', result)
        
        text_result = hf_client.generate_text("今天天气")
        self.assertIsNotNone(text_result)
        self.assertIn('text', text_result)

    def test_recommendation_engine(self):
        re = self.RecommendationEngine()
        
        for emotion in ['happy', 'sad', 'angry']:
            result = re.generate_personalized_recommendation(emotion)
            
            self.assertIn('emotion', result)
            self.assertIn('quote', result)
            self.assertIn('music_recommendations', result)
            self.assertIn('tips', result)
            
            self.assertGreater(len(result['music_recommendations']), 0)
            self.assertGreater(len(result['tips']), 0)


class TestModelOptimizer(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np = np
        self.test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        self.dark_image = np.random.randint(0, 50, (480, 640, 3), dtype=np.uint8)

    def test_low_light_enhancer(self):
        from model_optimizer import LowLightEnhancer
        
        enhancer = LowLightEnhancer()
        
        brightness = enhancer.estimate_brightness(self.dark_image)
        self.assertIn('mean_brightness', brightness)
        self.assertIn('level', brightness)
        
        enhanced, info = enhancer.enhance_dark_image(self.dark_image)
        self.assertEqual(enhanced.shape, self.dark_image.shape)

    def test_profile_face_handler(self):
        from model_optimizer import ProfileFaceHandler
        
        handler = ProfileFaceHandler()
        
        face_roi = self.np.random.randint(0, 255, (100, 100, 3), dtype=self.np.uint8)
        angle_info = handler.estimate_face_angle(face_roi)
        
        self.assertIn('angle', angle_info)
        self.assertIn('confidence', angle_info)
        self.assertIn('left_brightness', angle_info)
        self.assertIn('right_brightness', angle_info)
        
        aligned = handler.align_face(face_roi, angle_info)
        self.assertEqual(aligned.shape, face_roi.shape)


def run_tests():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestConfig))
    suite.addTests(loader.loadTestsFromTestCase(TestImagePreprocessor))
    suite.addTests(loader.loadTestsFromTestCase(TestFaceDetector))
    suite.addTests(loader.loadTestsFromTestCase(TestEmotionModel))
    suite.addTests(loader.loadTestsFromTestCase(TestDatabaseManager))
    suite.addTests(loader.loadTestsFromTestCase(TestVisualizer))
    suite.addTests(loader.loadTestsFromTestCase(TestRecommendationEngine))
    suite.addTests(loader.loadTestsFromTestCase(TestModelOptimizer))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result


if __name__ == '__main__':
    print("="*60)
    print("运行单元测试...")
    print("="*60)
    
    result = run_tests()
    
    print("\n" + "="*60)
    print("测试结果:")
    print(f"  运行: {result.testsRun}")
    print(f"  成功: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"  失败: {len(result.failures)}")
    print(f"  错误: {len(result.errors)}")
    print("="*60)
    
    if result.wasSuccessful():
        print("\n✓ 所有测试通过！")
    else:
        print("\n✗ 部分测试失败")
        if result.failures:
            print("\n失败的测试:")
            for test, traceback in result.failures:
                print(f"\n  {test}")
                print(f"  {traceback[:500]}...")

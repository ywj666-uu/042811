import sys
import os
import warnings
warnings.filterwarnings('ignore')

from config import BASE_DIR, create_directories

create_directories()

from face_detector import FaceDetector, ImagePreprocessor
from emotion_model import EmotionModel
from camera_processor import CameraCapture, EmotionProcessor
from database_manager import UserManager, EmotionDataManager
from visualizer import EmotionVisualizer, ReportGenerator
from recommendation_engine import (
    HuggingFaceClient, MusicRecommender, QuoteGenerator, RecommendationEngine
)
from model_optimizer import LowLightEnhancer, ProfileFaceHandler, RobustFaceDetector, ModelEvaluator


def initialize_components():
    print("正在初始化系统组件...")
    
    print("  - 初始化图像预处理器...")
    image_preprocessor = ImagePreprocessor()
    
    print("  - 初始化人脸检测器...")
    face_detector = FaceDetector()
    
    print("  - 初始化低光照增强器...")
    low_light_enhancer = LowLightEnhancer()
    
    print("  - 初始化侧脸处理器...")
    profile_handler = ProfileFaceHandler()
    
    print("  - 初始化鲁棒人脸检测器...")
    robust_face_detector = RobustFaceDetector(
        face_detector=face_detector,
        low_light_enhancer=low_light_enhancer,
        profile_handler=profile_handler
    )
    
    print("  - 初始化情绪识别模型...")
    emotion_model = EmotionModel()
    
    model_loaded = False
    model_path = emotion_model.config['model_path']
    if os.path.exists(model_path):
        try:
            emotion_model.load_model()
            model_loaded = True
            print(f"    ✓ 已加载预训练模型: {model_path}")
        except Exception as e:
            print(f"    ⚠ 加载模型失败: {e}")
    
    if not model_loaded:
        print("    ⚠ 未找到预训练模型，将使用未训练的模型")
        print("    提示: 可以使用 train_model() 函数训练模型")
    
    print("  - 初始化摄像头捕获器...")
    camera_capture = CameraCapture()
    
    print("  - 初始化情绪处理器...")
    emotion_processor = EmotionProcessor(
        face_detector=face_detector,
        emotion_model=emotion_model,
        image_preprocessor=image_preprocessor
    )
    
    print("  - 初始化用户管理器...")
    user_manager = UserManager()
    
    print("  - 初始化情绪数据管理器...")
    emotion_data_manager = EmotionDataManager()
    
    print("  - 初始化可视化器...")
    visualizer = EmotionVisualizer()
    
    print("  - 初始化报告生成器...")
    report_generator = ReportGenerator(visualizer=visualizer)
    
    print("  - 初始化Hugging Face客户端...")
    hf_client = HuggingFaceClient()
    if hf_client.api_key:
        print("    ✓ Hugging Face API Key 已配置")
    else:
        print("    ⚠ 未配置Hugging Face API Key，将使用备用功能")
    
    print("  - 初始化音乐推荐器...")
    music_recommender = MusicRecommender()
    
    print("  - 初始化语录生成器...")
    quote_generator = QuoteGenerator()
    
    print("  - 初始化推荐引擎...")
    recommendation_engine = RecommendationEngine(
        huggingface_client=hf_client,
        music_recommender=music_recommender,
        quote_generator=quote_generator
    )
    
    print("  - 初始化模型评估器...")
    model_evaluator = ModelEvaluator(
        emotion_model=emotion_model,
        face_detector=face_detector
    )
    
    print("\n所有组件初始化完成！\n")
    
    return {
        'image_preprocessor': image_preprocessor,
        'face_detector': face_detector,
        'low_light_enhancer': low_light_enhancer,
        'profile_handler': profile_handler,
        'robust_face_detector': robust_face_detector,
        'emotion_model': emotion_model,
        'camera_capture': camera_capture,
        'emotion_processor': emotion_processor,
        'user_manager': user_manager,
        'emotion_data_manager': emotion_data_manager,
        'visualizer': visualizer,
        'report_generator': report_generator,
        'hf_client': hf_client,
        'music_recommender': music_recommender,
        'quote_generator': quote_generator,
        'recommendation_engine': recommendation_engine,
        'model_evaluator': model_evaluator
    }


def run_gui_application(components):
    print("启动图形界面模式...\n")
    
    from PyQt5.QtWidgets import QApplication, QMessageBox
    from gui_interface import LoginDialog, MainWindow, run_application
    
    app = run_application()
    
    login_dialog = LoginDialog(components['user_manager'])
    
    if login_dialog.exec_() == LoginDialog.Accepted:
        current_user = login_dialog.current_user
        
        main_window = MainWindow(
            user=current_user,
            user_manager=components['user_manager'],
            emotion_data_manager=components['emotion_data_manager'],
            camera_capture=components['camera_capture'],
            emotion_processor=components['emotion_processor'],
            visualizer=components['visualizer'],
            recommendation_engine=components['recommendation_engine']
        )
        
        main_window.show()
        
        sys.exit(app.exec_())
    else:
        print("用户取消登录")
        sys.exit(0)


def run_cli_demo(components):
    print("="*60)
    print("实时微表情情绪反馈系统 - 命令行演示模式")
    print("="*60)
    print("\n可用功能:")
    print("  1. 用户管理演示")
    print("  2. 情绪检测演示（无摄像头）")
    print("  3. 可视化演示")
    print("  4. 推荐系统演示")
    print("  5. 启动图形界面")
    print("  6. 训练模型")
    print("  0. 退出")
    
    while True:
        choice = input("\n请选择功能 (0-6): ")
        
        if choice == '0':
            print("感谢使用，再见！")
            break
        
        elif choice == '1':
            _demo_user_management(components)
        
        elif choice == '2':
            _demo_emotion_detection(components)
        
        elif choice == '3':
            _demo_visualization(components)
        
        elif choice == '4':
            _demo_recommendation(components)
        
        elif choice == '5':
            run_gui_application(components)
        
        elif choice == '6':
            _demo_training(components)
        
        else:
            print("无效选择，请重试")


def _demo_user_management(components):
    print("\n--- 用户管理演示 ---\n")
    
    user_manager = components['user_manager']
    
    print("当前用户列表:")
    users = user_manager.list_users()
    if users:
        for u in users:
            print(f"  - ID: {u['id']}, 用户名: {u['username']}, 显示名: {u['display_name']}")
    else:
        print("  暂无用户")
    
    action = input("\n是否要创建测试用户? (y/n): ")
    if action.lower() == 'y':
        username = input("请输入用户名: ")
        password = input("请输入密码: ")
        display_name = input("请输入显示名称（可选）: ")
        
        user = user_manager.create_user(
            username=username,
            password=password,
            display_name=display_name if display_name else username
        )
        
        if user:
            print(f"\n✓ 用户创建成功: {user}")
        else:
            print("\n✗ 用户创建失败，用户名可能已存在")


def _demo_emotion_detection(components):
    print("\n--- 情绪检测演示 ---\n")
    
    import numpy as np
    
    emotion_model = components['emotion_model']
    
    print("由于没有实时摄像头，将使用模拟数据演示情绪检测功能。")
    print("\n可用情绪类型:")
    for emotion, cn in emotion_model.emotion_cn.items():
        print(f"  - {emotion}: {cn}")
    
    print("\n模拟预测...")
    
    test_emotions = ['happy', 'sad', 'angry', 'surprise', 'neutral']
    
    for emotion in test_emotions:
        mock_predictions = {e: 10.0 for e in emotion_model.emotions}
        mock_predictions[emotion] = 70.0
        
        mock_result = {
            'emotion': emotion,
            'emotion_cn': emotion_model.emotion_cn[emotion],
            'confidence': 75.5,
            'predictions': mock_predictions
        }
        
        print(f"\n检测到情绪: {mock_result['emotion_cn']}")
        print(f"置信度: {mock_result['confidence']:.1f}%")
        print(f"详细预测: {mock_result['predictions']}")
    
    print("\n提示: 在图形界面模式下，可以使用真实摄像头进行实时检测")


def _demo_visualization(components):
    print("\n--- 可视化演示 ---\n")
    
    visualizer = components['visualizer']
    report_generator = components['report_generator']
    
    print("创建模拟情绪历史数据...")
    
    import random
    from datetime import datetime, timedelta
    
    emotion_history = []
    emotions = ['happy', 'sad', 'angry', 'surprise', 'neutral', 'fear', 'disgust']
    
    for i in range(50):
        emotion = random.choice(emotions)
        emotion_history.append({
            'emotion': emotion,
            'confidence': random.uniform(60, 95),
            'predictions': {e: random.uniform(0, 30) for e in emotions}
        })
    
    for e in emotions[:3]:
        for i in range(10):
            emotion_history.append({
                'emotion': e,
                'confidence': random.uniform(70, 95),
                'predictions': {e2: random.uniform(0, 30) for e2 in emotions}
            })
    
    print(f"创建了 {len(emotion_history)} 条模拟情绪记录")
    
    print("\n生成情绪热力图...")
    heatmap_path = BASE_DIR / 'output' / 'heatmaps' / 'demo_heatmap.png'
    result = visualizer.create_emotion_heatmap(emotion_history, save_path=str(heatmap_path))
    if result:
        print(f"✓ 热力图已保存: {heatmap_path}")
    
    mock_stats = {
        'statistics': {
            'happy': {'count': 25, 'avg_confidence': 82.5, 'percentage': 35.7},
            'neutral': {'count': 20, 'avg_confidence': 75.0, 'percentage': 28.6},
            'sad': {'count': 10, 'avg_confidence': 70.0, 'percentage': 14.3},
            'angry': {'count': 8, 'avg_confidence': 68.0, 'percentage': 11.4},
            'surprise': {'count': 7, 'avg_confidence': 72.0, 'percentage': 10.0}
        },
        'total_records': 70
    }
    
    print("\n生成饼图...")
    pie_path = BASE_DIR / 'output' / 'reports' / 'demo_pie.png'
    result = visualizer.create_pie_chart(mock_stats, save_path=str(pie_path))
    if result:
        print(f"✓ 饼图已保存: {pie_path}")
    
    print("\n生成柱状图...")
    bar_path = BASE_DIR / 'output' / 'reports' / 'demo_bar.png'
    result = visualizer.create_bar_chart(mock_stats, save_path=str(bar_path))
    if result:
        print(f"✓ 柱状图已保存: {bar_path}")
    
    print("\n生成会话报告...")
    mock_session = {
        'id': 'demo-session-001',
        'start_time': datetime.now() - timedelta(hours=1),
        'end_time': datetime.now(),
        'total_frames': 70
    }
    
    report_path = BASE_DIR / 'output' / 'reports' / 'demo_report.json'
    report = report_generator.generate_session_report(
        mock_session, mock_stats, output_path=str(report_path)
    )
    print(f"✓ 报告已保存: {report_path}")
    
    print("\n报告摘要:")
    print(f"  标题: {report['title']}")
    print(f"  生成时间: {report['generated_at']}")
    print(f"  总记录数: {report['statistics']['total_records']}")
    print(f"  主导情绪: {report['dominant_emotion']}")
    
    print("\n可视化演示完成！")


def _demo_recommendation(components):
    print("\n--- 推荐系统演示 ---\n")
    
    recommendation_engine = components['recommendation_engine']
    quote_generator = components['quote_generator']
    music_recommender = components['music_recommender']
    
    test_emotions = ['happy', 'sad', 'angry', 'fear', 'neutral']
    
    for emotion in test_emotions:
        emotion_cn = EMOTION_CONFIG['emotion_cn'][emotion]
        print(f"\n{'='*40}")
        print(f"情绪: {emotion_cn}")
        print(f"{'='*40}")
        
        quote_data = quote_generator.get_quote_with_context(emotion)
        print(f"\n【语录推荐】")
        print(f"{quote_data['context']}")
        print(f"\"{quote_data['quote']}\"")
        
        music_recs = music_recommender.recommend(emotion, count=2)
        print(f"\n【音乐推荐】")
        for i, music in enumerate(music_recs, 1):
            print(f"  {i}. {music['title']} - {music['artist']}")
            print(f"     风格: {music['genre']}")
        
        rec_result = recommendation_engine.generate_personalized_recommendation(emotion)
        print(f"\n【个性化建议】")
        for tip in rec_result['tips'][:3]:
            print(f"  • {tip}")
    
    print("\n\n--- 文本情感分析演示 ---\n")
    
    test_texts = [
        "今天天气真好，心情特别愉快！",
        "这个项目太让人头疼了，总是出错。",
        "明天要考试了，好紧张啊。"
    ]
    
    for text in test_texts:
        print(f"\n文本: \"{text}\"")
        
        result = recommendation_engine.analyze_and_recommend(text_input=text)
        
        if result.get('sentiment_analysis'):
            sa = result['sentiment_analysis']
            sentiment_cn = {
                'positive': '积极',
                'negative': '消极',
                'neutral': '中性'
            }.get(sa['sentiment'], sa['sentiment'])
            
            print(f"情感分析结果: {sentiment_cn} (置信度: {sa['confidence']:.1f}%)")


def _demo_training(components):
    print("\n--- 模型训练演示 ---\n")
    
    emotion_model = components['emotion_model']
    
    print("模型摘要:")
    print(emotion_model.get_model_summary())
    
    print("\n⚠ 注意: 完整的模型训练需要FER-2013数据集")
    print("数据集下载地址: https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data")
    
    print("\n请将数据集CSV文件放置在:")
    print(f"  {BASE_DIR / 'data' / 'fer2013' / 'fer2013.csv'}")
    
    print("\n训练配置:")
    from config import TRAINING_CONFIG
    print(f"  批次大小: {TRAINING_CONFIG['batch_size']}")
    print(f"  最大轮数: {TRAINING_CONFIG['epochs']}")
    print(f"  学习率: {TRAINING_CONFIG['learning_rate']}")
    print(f"  数据增强: {'启用' if TRAINING_CONFIG['data_augmentation'] else '禁用'}")
    
    print("\n训练完成后，模型将保存到:")
    print(f"  {EMOTION_CONFIG['model_path']}")


def main():
    print("\n" + "="*60)
    print("    实时微表情情绪反馈系统")
    print("    Real-time Micro-expression Emotion Feedback System")
    print("="*60)
    print("\n版本: 1.0.0")
    print(f"工作目录: {BASE_DIR}")
    print(f"Python版本: {sys.version}")
    print("="*60 + "\n")
    
    components = initialize_components()
    
    if len(sys.argv) > 1:
        if sys.argv[1] == '--gui':
            run_gui_application(components)
        elif sys.argv[1] == '--cli':
            run_cli_demo(components)
        elif sys.argv[1] == '--help':
            print("用法: python main.py [选项]")
            print("\n选项:")
            print("  --gui      启动图形界面模式（默认）")
            print("  --cli      启动命令行演示模式")
            print("  --help     显示此帮助信息")
        else:
            print(f"未知选项: {sys.argv[1]}")
            print("使用 --help 查看帮助信息")
    else:
        if '--no-gui' in sys.argv:
            run_cli_demo(components)
        else:
            try:
                from PyQt5.QtWidgets import QApplication
                run_gui_application(components)
            except ImportError:
                print("警告: 未安装PyQt5，将使用命令行模式")
                run_cli_demo(components)


if __name__ == '__main__':
    main()

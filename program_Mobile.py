import numpy as np
import tensorflow as tf
import cv2
from tensorflow.keras.layers import Layer, GlobalAveragePooling2D, GlobalMaxPooling2D, Dense, Conv2D, Activation, Multiply
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from tensorflow.keras.backend import mean, max
from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.image import Image as KivyImage
from kivy.uix.filechooser import FileChooserIconView
from kivy.uix.popup import Popup
from kivy.uix.label import Label
from kivy.uix.spinner import Spinner
from kivy.graphics.texture import Texture
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.graphics import Color, Rectangle

Window.clearcolor = (0.96, 0.96, 0.96, 1)  # Warna background putih abu muda


# CBAM Layer
@tf.keras.utils.register_keras_serializable()
class CBAM(Layer):
    def __init__(self, filters, ratio=8, **kwargs):
        super(CBAM, self).__init__(**kwargs)
        self.filters = filters
        self.ratio = ratio

    def build(self, input_shape):
        self.channel_avg_pool = GlobalAveragePooling2D(keepdims=True)
        self.channel_max_pool = GlobalMaxPooling2D(keepdims=True)

        self.shared_dense_1 = Dense(self.filters // self.ratio, activation='relu', use_bias=False)
        self.shared_dense_2 = Dense(self.filters, activation='sigmoid', use_bias=False)

        self.conv = Conv2D(1, kernel_size=7, strides=1, padding='same', activation='sigmoid', use_bias=False)
        super(CBAM, self).build(input_shape)

    def call(self, inputs):
        avg_pool = self.channel_avg_pool(inputs)
        max_pool = self.channel_max_pool(inputs)

        avg_out = self.shared_dense_2(self.shared_dense_1(avg_pool))
        max_out = self.shared_dense_2(self.shared_dense_1(max_pool))
        channel_attention = Activation('sigmoid')(avg_out + max_out)

        channel_refined = Multiply()([inputs, channel_attention])

        avg_pool_spatial = mean(channel_refined, axis=-1, keepdims=True)
        max_pool_spatial = max(channel_refined, axis=-1, keepdims=True)
        spatial_attention = self.conv(tf.concat([avg_pool_spatial, max_pool_spatial], axis=-1))

        return Multiply()([channel_refined, spatial_attention])


class MainMenu(BoxLayout):
    def __init__(self, **kwargs):
        super(MainMenu, self).__init__(**kwargs)
        self.orientation = 'vertical'
        self.padding = 20
        self.spacing = 15

# Tambahkan background abu muda
        with self.canvas.before:
            Color(0.96, 0.96, 0.96, 1)
            self.rect = Rectangle(size=self.size, pos=self.pos)
        self.bind(size=self._update_rect, pos=self._update_rect)

        self.model_selector = Spinner(
    text='Select Model',
    values=['Potato Leaf', 'Citrus Leaf', 'Banana Leaf'],
    size_hint=(1, 0.1),
    background_color=(0.4, 0.6, 0.8, 1),
    color=(1, 1, 1, 1),
    font_size=16
)

        self.add_widget(self.model_selector)

        # Tombol upload gambar
        self.upload_btn = Button(
            text='Upload Image',
            size_hint=(1, 0.1),
            background_color=(0.3, 0.5, 0.7, 1),
            color=(1, 1, 1, 1),
            font_size=16
        )
        self.upload_btn.bind(on_press=self.upload_image)
        self.add_widget(self.upload_btn)

        self.image_display = KivyImage(size_hint=(1, 0.5))
        self.add_widget(self.image_display)

         # Label hasil klasifikasi
        self.result_label = Label(
            text='Result will appear here.',
            size_hint=(1, 0.1),
            font_size=18,
            color=(0, 0, 0, 1)
        )
        self.add_widget(self.result_label)

        # Tombol klasifikasi
        self.classify_btn = Button(
            text='Show Classification Result',
            size_hint=(1, 0.1),
            background_color=(0.2, 0.6, 0.4, 1),
            color=(1, 1, 1, 1),
            font_size=16
        )
        self.classify_btn.bind(on_press=self.classify_image)
        self.classify_btn.disabled = True
        self.add_widget(self.classify_btn)

         # Tombol buka kamera
        self.camera_btn = Button(
            text='Open Camera',
            size_hint=(1, 0.1),
            background_color=(0.5, 0.4, 0.6, 1),
            color=(1, 1, 1, 1),
            font_size=16
        )
        self.camera_btn.bind(on_press=self.open_camera)
        self.add_widget(self.camera_btn)

        self.capture_btn = Button(text='Capture Image', size_hint=(1, 0.1))
        self.capture_btn.bind(on_press=self.capture_image)
        self.add_widget(self.capture_btn)

        self.cap = None
        self.selected_image_path = None
def _update_rect(self, instance, value):
    self.rect.pos = self.pos
    self.rect.size = self.size

    def open_camera(self, instance):
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            Clock.schedule_interval(self.update_camera, 1.0 / 30.0)

    def update_camera(self, dt):
        if self.cap is not None:
            ret, frame = self.cap.read()
            if ret:
                buffer = cv2.flip(frame, 0).tobytes()
                texture = Texture.create(size=(frame.shape[1], frame.shape[0]), colorfmt='bgr')
                texture.blit_buffer(buffer, colorfmt='bgr', bufferfmt='ubyte')
                self.image_display.texture = texture

    def capture_image(self, instance):
        if self.cap is not None:
            ret, frame = self.cap.read()
            if ret:
                cv2.imwrite("captured_image.jpg", frame)
                self.selected_image_path = "captured_image.jpg"
                self.image_display.source = "captured_image.jpg"
                self.image_display.reload()
                self.classify_btn.disabled = False
                self.cap.release()
                self.cap = None

    def upload_image(self, instance):
        filechooser = FileChooserIconView()
        filechooser.bind(on_submit=self.load_image)
        self.popup = Popup(title='Select Image', content=filechooser, size_hint=(0.9, 0.9))
        self.popup.open()

    def load_image(self, instance, selection, touch):
        if selection:
            self.selected_image_path = selection[0]
            self.image_display.source = self.selected_image_path
            self.image_display.reload()
            self.classify_btn.disabled = False
            self.popup.dismiss()

    def classify_image(self, instance):
        if self.selected_image_path:
            self.perform_classification(self.selected_image_path)

    def perform_classification(self, img_path):
        model_mapping = {
            'Potato Leaf': ('model_VGG19_dengan_CBAM_kentang.keras', ['Early_Blight', 'Healthy', 'Late_Blight']),
            'Citrus Leaf': ('model_VGG19_dengan_CBAM_jeruk.keras', ['Blackspot', 'Canker', 'Greening', 'Young_Healthy', 'Healthy']),
            'Banana Leaf': ('model_VGG19_dengan_CBAM_pisang.keras', ['Cordana', 'Healthy', 'Pestalotiopsis', 'Sigatoka'])
        }

        selected_model = self.model_selector.text
        if selected_model not in model_mapping:
            self.result_label.text = "Please select a model first."
            return

        model_path, labels = model_mapping[selected_model]
        try:
            model = load_model(model_path, custom_objects={'CBAM': CBAM})
            img = image.load_img(img_path, target_size=(224, 224))
            img_array = image.img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            prediction = model.predict(img_array)
            predicted_class = np.argmax(prediction[0])
            confidence = prediction[0][predicted_class] * 100

            result_text = f"{labels[predicted_class]} ({confidence:.2f}%)"
        except Exception as e:
            result_text = f"Error: {str(e)}"

        self.result_label.text = f"Result: {result_text}"


class MyApp(App):
    def build(self):
        return MainMenu()


if __name__ == '__main__':
    MyApp().run()

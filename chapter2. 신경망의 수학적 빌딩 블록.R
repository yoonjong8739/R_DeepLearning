# 2.1 신경망 둘러보기
#install.packages("tensorflow")
#library(tensorflow)
#install_tensorflow()

#Using Python: D:/anaconda3/python.exe
#Creating virtual environment "r-tensorflow" ... 
#+ "D:/anaconda3/python.exe" -m venv "C:/Users/사용자명/OneDrive/문서/.virtualenvs/r-tensorflow"
#Done!
#  Installing packages: pip, wheel, setuptools
#+ "C:/Users/사용자명/OneDrive/문서/.virtualenvs/r-tensorflow/Scripts/python.exe" -m pip install --upgrade pip wheel setuptools
#Requirement already satisfied: pip in c:\users\사용자명\onedrive\문서\virtua~1\r-tens~1\lib\site-packages (23.2.1)

## MNIST 데이터셋 불러오기
library(keras3)
library(tensorflow)
library(dplyr)

mnist <- dataset_mnist()
train_images <- mnist$train$x
train_labels <- mnist$train$y
test_images <- mnist$test$x
test_labels <- mnist$test$y

str(train_images)
str(train_labels)
str(test_images)
str(test_labels)

network <- keras_model_sequential() %>% 
  layer_dense(units = 512, activation = "relu", input_shape = c(28 * 28)) %>% 
  layer_dense(units = 10, activation = "softmax")
summary(network)

# 손실함수: 신경망이 훈련 데이터에서 성능을 측정하는 방법과 올바른 방향으로 조정하는 방법
# 옵티마이저: 손실함수 기반으로 신경망을 갱신하는 매커니즘

## 컴파일 단계
network %>% compile(
  optimizer = optimizer_rmsprop(),  # 옵티마이저
  loss = loss_categorical_crossentropy(),  # 손실함수(다중분류)
  metrics = metric_categorical_accuracy()  # 평가지표
)

## 이미지 데이터 준비
train_images <- array_reshape(train_images, c(60000, 28*28)) # 3차원을 2차원으로 변환
train_images <- train_images / 255  # 정규화 -> 픽셀값을 0 ~ 1사이의 값으로 최종 변환

test_images <- array_reshape(test_images, c(10000, 28*28))
test_images <- test_images / 255

## 레이블 준비하기
train_labels <- to_categorical(train_labels)
test_labels <- to_categorical(test_labels)

## 모델 적합 및 평가
network %>% fit(train_images, train_labels, epochs = 5, batch_size = 128)

metrics <- network %>% evaluate(test_images, test_labels)
metrics

## 테스트 데이터 예측
network %>% predict_on_batch(test_images[1:10, ])
network %>% predict(test_images[1:10, ])

pred_classes <- apply(network %>% predict(test_images[1:10,]), 1, which.max) - 1  # MNIST 레이블은 0~9이므로 1 빼줍니다.
pred_classes

# 2.2 신경망에 대한 데이터 표현
# 텐서: 임의의 차원 수로 이뤄진 벡터 및 행렬을 일반화한 것
## 2.2.1 스칼라
# 스칼라: 숫자가 1개뿐인 텐서

## 2.2.2 벡터
# 벡터: 1차원 배열로 구성된 수
x <- c(12, 3, 6, 14, 10)
str(x)
dim(as.array(x))

## 2.2.3 행렬
x <- matrix(rep(0, 3*5), nrow = 3, ncol = 5)
x
dim(x)

## 2.2.4 3D 텐서 및 고차원 텐서
x <- array(rep(0, 2*3*2), dim = c(2,3,2))
str(x)
dim(x)

## 2.2.5 주요 특성
# 텐서의 3가지 특성
# 1. 축의 수
# 2. 모양
# 3. 데이터 유형

library(keras3)
mnist <- dataset_mnist()
train_images <- mnist$train$x
train_labels <- mnist$train$y
test_images <- mnist$test$x
test_labels <- mnist$test$y

length(dim(train_images))  # 축의 수
dim(train_images)  # 모양
typeof(train_images)

digit <- train_images[5,,]  # 데이터셋 5번째 표본
plot(as.raster(digit, max = 255))
plot(as.raster(test_images[5,,], max = 255))

## 2.2.6 R에서 텐서 다루기
my_slice <- train_images[10:99,,]  # 텐서 슬라이싱
dim(my_slice)

my_slice <- train_images[, 15:28, 15:28]  # 모든 이미지의 오른쪽 하단 14x14 픽셀 선택
dim(my_slice)

## 2.2.7 데이터 배치 개념
batch <- train_images[1:128,,]  # 1번째 배치
batch <- train_images[129:256,,]  # 2번째 배치

## 2.2.8 데이터 텐서의 실제 사례
# 벡터 데이터: 2D 텐서
# 시퀀스 데이터: 3D 텐서
# 이미지: 4D 텐서
# 비디오: 5D 텐서









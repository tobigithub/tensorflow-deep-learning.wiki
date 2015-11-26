The [Alexnet demo](https://github.com/tensorflow/tensorflow/blob/master/tensorflow/models/image/alexnet/alexnet_benchmark.py) is a timing benchmark for AlexNet inference.

```
root@fb729273837c:/tensorflow# python tensorflow/models/image/alexnet/alexnet_benchmark.py --batch_size 10  --num_batches 10
conv1   [10, 55, 55, 64]
pool1   [10, 27, 27, 64]
conv2   [10, 27, 27, 192]
pool2   [10, 13, 13, 192]
conv3   [10, 13, 13, 384]
conv4   [10, 13, 13, 256]
conv5   [10, 13, 13, 256]
pool5   [10, 6, 6, 256]
I tensorflow/core/common_runtime/local_device.cc:25] Local device intra op parallelism threads: 8
I tensorflow/core/common_runtime/local_session.cc:45] Local session inter op parallelism threads: 8
2015-11-26 20:50:38.064129: Forward across 10 steps, 0.170 +/- 0.058 sec / batch
2015-11-26 20:50:54.550445: Forward-backward across 10 steps, 0.746 +/- 0.250 sec / batch
```

---
### LINKS

* [Jetson TK1](http://www.drdobbs.com/embedded-systems/nvidia-jetson-tk1-reviewed/240168804) - Nvidia Jetson TK1 Reviewed
* [JTK1 power](http://elinux.org/Jetson/Computer_Vision_Performance#Power_draw_during_computer_vision_tasks) - power draw of Jetson TK1 boards
* []() - ACCELERATED COMPUTING: THE PATH FORWARD

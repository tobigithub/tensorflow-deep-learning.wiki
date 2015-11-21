**Installing tensorflow** is relatively straightforward (easy). The TensorFlow tutorial website provides detailed [setup instructions](http://www.tensorflow.org/get_started/os_setup.md). TensorFlow can use CPU and GPU (graphic card streaming processors). **But wait a minute!** Where is Windows, where is OpenCL support? Well so far it is only supported under LINUX/UBUNTU and Mac OSX and NVIDIA CUDA.

----

### **WINDOWS installation**

TensorFlow is not available under Windows. There are only virtual machine options. Or this [docker hack](https://caffinc.github.io/2015/11/tensorflow-windows/). Well its not rally a hack it just installs a docker linux VM and proceeds from there. The problem with using VMs is that no CUDA or OPENCL driver is available (yet) that can pass native GPU instructions through the VM layer. That means tensorflow with GPU option will compile, but will not be able to use the GPU in an virtual machine (VM). 

Recommended installation of tensorflow under WINDOWS: 

1. Download the free [VirtualBox](https://www.virtualbox.org/wiki/Downloads) or use [VMWare](http://store.vmware.com) 

2. Then download the UBUNTU [ISO](http://www.ubuntu.com/download/desktop) disk and 

3. Proceed to use the Linux installation options.

---

### **LINUX and UBUNTU installation**

This installation setup works for UBUNTU. I tried CentOS but failed with yum, not sure why. Anyway, UBUNTU works fine. It is important to use the older Python 2.7 and **not Python 3.4** or others. Also if the PIP package manager is not installed yet it needs to be downloaded and installed. The installation requires root or sudo. 

0) Make directory tensorflow

1) Download and save https://bootstrap.pypa.io/get-pip.py

2) sudo python2.7 get-pip.py

3) sudo python2.7 -m pip install https://storage.googleapis.com/tensorflow/linux/cpu/tensorflow-0.5.0-cp27-none-linux_x86_64.whl

4) call python

5) copy/paste first tensorflow program

````
# Hello World in TensorFlow
import tensorflow as tf
hello = tf.constant('Hello, TensorFlow!')
sess = tf.Session()
print sess.run(hello)
# END
````

---

### **MacOSX installation**

That works, I have seen it. 

````
# Only CPU-version is available at the moment.
$ pip install https://storage.googleapis.com/tensorflow/mac/tensorflow-0.5.0-py2-none-any.whl
````

---

### **Other issues** 

Currently (Nov 2015) tensorflow depends on Python 2.7 and Bazel (make environment from Google) and pip (python package manager tool) and CUDA (NVIDIA GPU library). That means platforms that utilized Python 3.1 or OSs that have no binaries for Bazel or computers with AMD chips and GPUs are doomed. In principle. 

----

### **LINKS**

[tf install](http://tensorflow.org/get_started/os_setup.md) - TensorFlow installation instructions from Google.

[TF EC2 install](https://gist.github.com/erikbern/78ba519b97b440e10640) - TensorFlow installation on a Amazon EC2 instance. 





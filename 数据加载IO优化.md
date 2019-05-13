深度学习的训练过程中，数据集通常很大，**数据加载**可能成为性能的瓶颈，尤其是当数据是以小文件存在的时候。

这里以`PyTorch`读取`ImageNet2012`的数据为例（共1281167张图片），总结了提高**数据加载**性能的几种方法。

训练时，数据的流向是：`硬盘 -> 内存 -> 显存`，可以从这两个流向中想些办法。

### 1、使用PIL-SIMD或accimage替换PIL

这个方法可以提高单张图片的读取速度。那是因为训练时，数据加载的耗时主要集中在从**硬盘**读数据到**内存**，最常使用的python库是[Pillow](https://github.com/python-pillow/Pillow)来实现的，所以能不能使用更快的库来替代Pillow呢？

[PyTrorch官方已经早就考虑过了](https://github.com/pytorch/vision)，下面是官方原文（github Torchvision项目）：

Torchvision currently supports the following image backends:

- [Pillow](https://python-pillow.org/) (default)
- [Pillow-SIMD](https://github.com/uploadcare/pillow-simd) - a **much faster** drop-in replacement for Pillow with SIMD. If installed will be used as the default.
- [accimage](https://github.com/pytorch/accimage) - if installed can be activated by calling `torchvision.set_image_backend('accimage')`

####  Pillow-SIMD

只需要卸载和安装几个库即可，python代码不用动。

- 安装依赖库zlib

  ```bash
  git clone https://github.com/madler/zlib.git
  cd zlib
  ./configure
  make test
  make install
  ```

- 安装依赖库zlib

  ```bash
  wget http://www.ijg.org/files/jpegsrc.v9c.tar.gz
  tar -xf jpegsrc.v9c.tar.gz
  cd jpeg-9c
  ./configure
  make
  make test
  make install
  ```

- 改变环境变量`LD_LIBRARY_PATH`，否则会报错`ImportError: libjpeg.so.9: cannot open shared object file: No such file or directory `

  ```bash
  export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/lib
  ```

- 安装Pillow-SIMD

  ```
  pip uninstall Pillow
  pip install Pillow-SIMD
  ```

#### accimage

- 安装Intel IPP：在这个[链接](https://registrationcenter.intel.com/en/products/postregistration/?sn=nvgw-9hhjlkk7&EmailID=wangdongxuking61@gmail.com&Sequence=2289436&dnld=t)下载Intel IPP，下载的文件名是l_ipp_2018.3.222.tgz，放到linux上解压后安装

  ```bash
  tar -xf l_ipp_2018.3.222.tgz
  cd l_ipp_2018.3.222
  ./install.sh
  ```

- 安装ibjpeg-turbo：在这个[链接](https://sourceforge.net/projects/libjpeg-turbo/files/2.0.0/ )下载，ubuntu下载[libjpeg-turbo-official_2.0.0_amd64.deb](https://sourceforge.net/projects/libjpeg-turbo/files/2.0.0/libjpeg-turbo-official_2.0.0_amd64.deb/download)，centos下载对应的rpm文件。ubuntu下会安装到`/opt/libjpeg-turbo/ `

  ```bash
  dpkg -i libjpeg-turbo-official_2.0.0_amd64.deb
  ```

- 编译安装accimage

  ```bash
  git clone https://github.com/pytorch/accimage.git
  cd accimage
  ```

  改setup.py文件：

  ```bash
  # 第53行的
  jpeg_turbo_root = '/usr/local/opt/jpeg-turbo'
  # 替换为
  jpeg_turbo_root = '/opt/libjpeg-turbo/'
  
  # 第57、58行
  'lib_dir':  join('/usr/local/opt/jpeg-turbo', 'lib'),
  'include_dir': join('/usr/local/opt/jpeg-turbo', 'include'),
  # 改为
  'lib_dir': join(jpeg_turbo_root, 'lib64'),
  'include_dir': join(jpeg_turbo_root, 'include'),
  ```

  再修改两个地方：

  ```bash
  # 改/opt/libjpeg-turbo/jconfig.h，注释下面这句
  #define HAVE_STDLIB_H
  
  # 把/opt/libjpeg-turbo/lib64:/opt/intel/ipp/lib/intel64添加到LD_LIBRARY_PATH 环境变量（否则python会报错找不到.so）
  export LD_LIBRARY_PATH=/opt/libjpeg-turbo/lib64:/opt/intel/ipp/lib/intel64:$LD_LIBRARY_PATH
  ```

  安装python-dev，防止出现错误：`fatal error: Python.h: No such file or directory`

  ```
  sudo apt-get install python-dev   # for python2.x installs
  sudo apt-get install python3-dev  # for python3.x installs
  ```

  在accimage文件夹下执行

  ```bash
  pip install scipy numpy
  ./test.sh
  ```

  如果要使用accimage，在python代码中要加入下面语句

  ```python
  import accimage
  torchvision.set_image_backend('accimage')
  ```

### 2、多进程异步读取

可以将`硬盘 -> 内存`这个过程做成异步加载：即开启很多个读数据进程，每个进程每次只读取一个batch的数据，读取后放到一个共享数据池中，数据池满就不再读取，数据池不满，就分配给进程读取batch的任务。而训练的每次迭代中，从数据池中拿1个batch，只要数据池不空，就可以做到数据读取的0耗时。

具体可参考`PyTorch`的`DataLoader`类。

### 3、内存到显存预加载

也可以将 `内存 -> 显存`这个过程做成异步的，训练的每次迭代开始时，要将Tensor数据加载到显存里，一般会运行10ms左右，可以开启一个进程或者线程，将下一次迭代的数据提前加载到显存中，这样下次迭代运行时，数据就已经在显存了，此时再把下下次的数据提前加载到显存，如此下去。

具体可参考`nvidia`的giuhub项目`apex`中的训练[脚本](<https://github.com/NVIDIA/apex/blob/master/examples/imagenet/main_amp.py>)，其中的`data_prefetcher`类。
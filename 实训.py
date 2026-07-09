# print('输出单个字符串')
# print('输出','多个信息','用，隔开',sep=',')
# print('设置','多个信息','的连接符',sep='*')
# print('%f' % 1.11)
# print('%.1f' % 1.11)
# print('%.3e' % 1.11)
# print('%.7g' % 1111.1111)
# print('我叫{}，今年{}岁。'.format('张三', 18))
# print('身高{0}，家住{1}。'.format( 180,'wuhan'))
# print('我大哥是{name}，今年{age}岁。'.format(age=20,name='张二'))
import numpy as np

str1='字符串的创建'
str2="另一种创建方法"
str3='''换行字符串的创建'''
# print(str1,str2,str3,sep='\n************\n')
# print(str1+str2)
# # 合并字符串
# print(str1*3)
# # 复制字符串
# print(str1.replace('创建','构建'))
# # 修改字符串
# print(str1.find('字'))
# # 查找特定字符
# print(str1[1])
# print(str1[:]) #从左往右
# print(str1[0::1])   #从左往右
# print(str1[::-1])#从右往左
# ## start_index和end_index全为正（+）索引的情况
# print(str1[2:4]) #step=1，从左往右取值，start_index=2到end_index=4同样表示从左往右取值。
# print(str1[:4])  #step=1，表示从左往右取值，而start_index省略时，表示从端点开始
#        #因此这里的端点是“起点”，即从“起点”值0开始一直取到end_index=4（该点不包括）。
# print(str1[:4:-1])#step=-1，从右往左取值，而start_index省略时，表示从端点开始
#         #因此这里的端点是“终点”，即从“终点”值9开始一直取到end_index=4（该点不包括）。
# print(str1[4:])   #step=1，从左往右取值，从start_index=4开始，一直取到“终点”值4。
# print(str1[6::-1]) #step=-1，从右往左取值，从start_index=4开始，一直取到“起点”0。
# ## start_index和end_index全为负（-）索引的情况
# print(str1[-1:-6:-1])  #step=-1，从右往左取值，start_index=-1到end_index=-6同样是从右往左取值。
# print(str1[-6:-1])  #step=1，从左往右取值，而start_index=-6到end_index=-1同样是从左往右取值。
# print(str1[:-4]) #step=1，从左往右取值，从“起点”开始一直取到end_index=-4（该点不包括）。
# print(str1[:-6:-1]) #step=-1，从右往左取值，从“终点”开始一直取到end_index=-6（该点不包括）。
# print(str1[-4:]) # step=1，从左往右取值，从start_index=-4开始，一直取到“终点”。
# print(str1[-4::-1]) #step=-1，从右往左取值，从start_index=-4开始，一直取到“起点”。
# list=[1,2,3,4]
# arr= np.array(list)
# print(arr)
# arr=np.array(list,dtype=float)
# print(arr)
# arr=np.array(list,dtype=float,ndmin=3)
# print(arr)
# print(arr.size)
# print(arr.shape)
# print(arr.ndim)
# print(arr.dtype)
# a=np.linspace(1, 5, num=5, endpoint=True)
# print('生成一个linspace数组\n',a)
# b1=np.logspace(1, 5, num=5, endpoint=True, base=2.0, dtype=None)
# print('上述linspace数组对应的logspace数组\n',b1)
# n=3
# arr=np.array([[1,2],[3,4]])
# print(np.ones(n))
# print(np.ones((n,n)))
# print(np.ones_like(arr))
# a=np.random.randint(1,5)
# print('生成一个随机整数\n',a)
# arr=np.random.randint(1,5,size=(2,3))
# print('生成一个随机数组\n',arr)
# arr=np.random.randint(1,5,(2,3))
# print('size可以不写\n',arr)
# print('生成一个数\n',np.random.random())
# print('生成一个一维数组\n',np.random.random(3))
# print('生成一个二维数组\n',np.random.random((3,2)))
# np.random.seed(2)
# a=np.random.random()
# np.random.seed(2)
# b=np.random.random()
# print('使用seed可以指定随机数',a,b)
# arr=np.arange(1,8)
# # print(arr)
# arr2=np.random.permutation(arr)
# print('打乱顺序后的数组\n',arr2)
arr=np.array([[1, 2, 3, 4, 5],
              [4, 5, 6, 7, 8],
              [7, 8, 9, 10, 11]])
# np.save("save_arr",arr)
# print('加载已保存的npy文件',np.load("save_arr.npy"))
#
# arr1=np.array([[0, 0, 0, 0, 0],
#               [4, 5, 6, 7, 8],
#               [7, 8, 9, 10, 11]])
# np.savez("save_arrz.npy",arr,arr1)
# data=np.load("save_arrz.npy.npz")
# print('查看已保存的npy.npz文件的目录\n',data.files)
# print('查看npy.npz文件中arr_1的数据\n',data['arr_1'])
# np.savez("save_arrz1.npz",test1=arr,第二格表=arr1)
# data1=np.load("save_arrz1.npz")
# print('查看已保存的npz文件的目录\n',data1.files)
# print('一维数组与标量运算\n',np.arange(3)+5)
# print('二维数组与一维数组运算\n',np.ones((3,3))+np.arange(3))
# print('两个维度有1的数组运算\n',np.arange(3).reshape(3,1)+np.arange(3))
# 1.    使用随机函数生成班级成绩
# 要求：
# 每个人的成绩都在一个随机区间中
# 生成三个班级的成绩
# 1.    使用随机函数生成班级成绩
# 要求：
# 每个人的成绩都在一个随机区间中
# 生成三个班级的成绩

import numpy as np
classall=np.zeros((150,10))
for stu in range(150):
    grade=np.random.permutation(np.arange(50,101))
    mingrade=min(grade)
    maxgrade=max(grade)
    classall[stu,:]=np.random.randint(mingrade,maxgrade+1,(1,10))
    classall[stu,0]=20210801+stu

class1,class2,class3=np.split(classall, 3, axis=0)
# 2.    三个班级的成绩存储在一个文件中
np.savez('虚拟班级成绩',一班=class1,二班=class2,三班=class3)
# 3.    读取数据后，根据要求切片
data=np.load('虚拟班级成绩.npz')
class1=data['一班']
# 要求
# 提取数学成绩
print(mathgrade=class1[:,2])
# 提取前10个同学的所有成绩
print(stu10=class1[:10,:])
# 提取所有奇数同学的主课成绩（语数外）
print(stuodd=class1[np.arange(0,50,2),1:4])
# 4.    提取高于80的数学成绩
class1[class1[:,2]>80,2]
# 5.    计算每科的最高成绩(
np.max(class1,axis=0)[1:10]
# 6.    将三个班级的成绩拼合在一起
class2=data['二班']
class3=data['三班']
classall=np.concatenate((class1,class2,class3),axis = 0)
# 7.    计算各科的方差
np.var(classall[:,1:10],axis=0)
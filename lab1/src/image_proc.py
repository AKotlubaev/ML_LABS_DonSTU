from PIL import Image
from scipy import ndimage as ndi
from sklearn.decomposition import PCA
from .io_utils import *


def panel(tag, captions, images):
    fig, axes = plt.subplots(1,len(images),figsize=(4*len(images),3.6))
    for ax,title,pixels in zip(axes,captions,images):
        ax.imshow(pixels,cmap="gray",vmin=0,vmax=255)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    save_figure(fig,"50_"+tag)


def pixels(z):
    return np.clip(np.rint(z),0,255).astype(np.uint8)


def compress(gray):
    h,w = gray.shape
    a = np.pad(gray,((0,-h%8),(0,-w%8)),mode="reflect")
    rows,cols = np.array(a.shape)//8
    blocks = a.reshape(rows,8,cols,8).transpose(0,2,1,3).reshape(-1,64)
    model = PCA(64,svd_solver="full")
    scores = model.fit_transform(blocks)
    rec = scores[:,:32] @ model.components_[:32] + model.mean_
    rec = rec.reshape(rows,cols,8,8).transpose(0,2,1,3).reshape(a.shape)
    restored = pixels(rec[:h,:w])
    panel("10a",["Яркость оригинала","PCA, 32 компоненты"],[gray,restored])
    mse = np.mean(scores**2,axis=0)[::-1].cumsum()[::-1]/64
    curve = np.r_[mse[1:],0.]
    np.savetxt(path("50_mse","csv"),curve,delimiter=",")
    print(f"MSE (32, блоки) = {curve[31]:.4f}, MSE (64) = {curve[-1]:.4f}")
    fig,ax = plt.subplots(figsize=(8,3))
    ax.plot(range(1,65),curve,".-")
    ax.set(xlabel="Число компонент",ylabel="MSE на пиксель")
    save_figure(fig,"50_10b")
    fig,axes = plt.subplots(4,4,figsize=(6,6),layout="constrained")
    for i,ax in enumerate(axes.flat):
        ax.imshow(model.components_[i].reshape(8,8),cmap="gray")
        ax.set_title(f"PC {i+1}",fontsize=9)
        ax.axis("off")
    save_figure(fig,"50_10c")


@task(50, "Обработка изображения средствами SciPy",
      "Использована предоставленная цветная фотография автомобиля. Для пространственного сжатия исследована яркость блоков 8 × 8. Перед разбиением недостающие строки отражены от края, при выводе удалены.")
def image(s):
    rgb = np.asarray(Image.open(ROOT/"data/image.jpg").convert("RGB"))
    print("Размер RGB:",rgb.shape)
    channels = np.moveaxis(rgb,-1,0)
    panel("01",["Оригинал","R","G","B"],[rgb,*channels])
    rot = ndi.rotate(rgb,40,axes=(0,1),reshape=True)
    panel("02",["Оригинал","Поворот на 40°"],[rgb,rot])
    gray = pixels(rgb @ [.299,.587,.114])
    panel("03",["Оригинал","Яркость"],[rgb,gray])
    hist = np.bincount(gray.ravel(),minlength=256)
    fig,ax = plt.subplots(figsize=(8,3))
    ax.bar(np.arange(256),hist,width=1)
    ax.set(xlabel="Яркость",ylabel="Число пикселей")
    save_figure(fig,"50_04")
    lo,hi = np.searchsorted(hist.cumsum(),gray.size*np.array([1/3,2/3]))
    print("Пороги яркости:",lo,hi)
    parts = [np.where(mask,gray,0) for mask in
             (gray<=lo,(gray>lo)&(gray<=hi),gray>hi)]
    panel("05",["Тени","Средние тона","Света"],parts)
    h,w = gray.shape
    y,x = np.ogrid[:h,:w]
    frame = rgb.copy()
    frame[(x-w/2)**2+(y-h/2)**2 >= (min(h,w)/2-8)**2] = 0
    panel("06",["Оригинал","Круглая рамка"],[rgb,frame])
    noise = np.random.default_rng(SEED).normal(0,25,rgb.shape)
    panel("07",["Оригинал","Шум, σ = 25"],[rgb,pixels(rgb+noise)])
    blur = ndi.gaussian_filter(rgb.astype(float),(2,2,0))
    panel("08",["Оригинал","Размытие, σ = 2"],[rgb,pixels(blur)])
    sharp = pixels(rgb+1.5*(rgb-blur))
    panel("09",["Оригинал","Резкость, коэффициент 1,5"],[rgb,sharp])
    compress(gray)

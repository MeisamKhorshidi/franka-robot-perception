"""Visual evidence for the RGB-D, sampling, localization and wrist experiments."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from geometry import WORKSPACE_MIN, WORKSPACE_MAX

METHODS = ["centroid", "bbox", "top_mean", "top_median"]
LABELS = ["Visible centroid", "Robust box", "Top mean", "Top median"]
COLORS = ["#a87535", "#466b99", "#048678", "#8b66b2"]


def save(fig, path):
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_cloud(ax, cloud, limit=9000, bounds=None):
    if len(cloud)>limit:
        cloud=cloud[np.random.default_rng(42).choice(len(cloud),limit,replace=False)]
    ax.scatter(*cloud[:,:3].T, c=np.clip(cloud[:,3:],0,1), s=2, alpha=.85, depthshade=False)
    lower, upper = bounds if bounds is not None else (WORKSPACE_MIN,WORKSPACE_MAX)
    ax.set(xlim=(lower[0],upper[0]),ylim=(lower[1],upper[1]),zlim=(lower[2],upper[2]),
           xlabel="X (m)",ylabel="Y (m)",zlabel="Z (m)")
    ax.set_box_aspect(upper-lower)
    ax.view_init(elev=26,azim=-58)
    ax.tick_params(labelsize=7)


def plot_results(out, fixed, wrists, sampling, loc):
    fig=plt.figure(figsize=(12,9),layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.06, 1, 0.94))
    for i,r in enumerate(fixed):
        ax=fig.add_subplot(3,3,i+1); ax.imshow(r["rgb"]);ax.set_title(r["name"].capitalize());ax.axis("off")
        ax=fig.add_subplot(3,3,i+4)
        im=ax.imshow(np.where(r["valid"],r["depth"],np.nan),cmap="viridis",vmin=.7,vmax=2.5)
        ax.axis("off")
        if i==2: fig.colorbar(im,ax=ax,shrink=.65,label="Depth (m)",extend="max")
        ax=fig.add_subplot(3,3,i+7,projection="3d");plot_cloud(ax,r["cloud"])
    fig.suptitle("RGB-D to world-frame point cloud | Three recorded observations",weight="bold",fontsize=15)
    save(fig,out/"reconstruction.png")

    r=fixed[-1]
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
    image=r["rgb"].copy()
    image[r["image_mask"]]=[0,255,255]
    axes[0].imshow(image);axes[0].set_title("Shifted cube | Segmented pixels");axes[0].axis("off")
    xyz=r["cube"][:,:3]
    axes[1].scatter(xyz[:,0]*1000,xyz[:,1]*1000,c=np.clip(r["cube"][:,3:],0,1),s=8,alpha=.55)
    axes[1].scatter(r["top"][:,0]*1000,r["top"][:,1]*1000,c="#008c8c",s=10,alpha=.55,label="Top band")
    axes[1].scatter(r["truth"][0]*1000,r["truth"][1]*1000,marker="*",s=140,c="black",label="True center (XY)")
    for key,label,color,marker in zip(METHODS,LABELS,COLORS,("x","s","^","D")):
        center=r["centers"][key]
        axes[1].scatter(center[0]*1000,center[1]*1000,marker=marker,c=color,s=80,label=label,zorder=5)
    axes[1].set(xlabel="World X (mm)",ylabel="World Y (mm)",title="Visible geometry and estimated centers")
    axes[1].set_aspect("equal");axes[1].grid(alpha=.2)
    axes[1].legend(fontsize=8,frameon=False,loc="upper left",bbox_to_anchor=(1,1))
    save(fig,out/"segmentation.png")

    fig,ax=plt.subplots(figsize=(10,4.6),layout="constrained")
    for i,r in enumerate(fixed):
        for j,(key,label,color) in enumerate(zip(METHODS,LABELS,COLORS)):
            row=next(a for a in loc if a["observation"]==r["name"] and a["estimator"]==key)
            b=ax.bar(i+(j-1.5)*.19,row["error_mm"],width=.17,color=color,label=label if i==0 else None)
            ax.bar_label(b,fmt="%.1f",padding=3,fontsize=9)
    ax.set_xticks(range(3),[r["name"].capitalize() for r in fixed])
    ax.set_ylabel("3D center error (mm)");ax.grid(axis="y",alpha=.2)
    ax.set_ylim(0,ax.get_ylim()[1]*1.22);ax.legend(ncol=4,frameon=False,fontsize=9,loc="upper center")
    ax.set_title("Localization | Visible-point bias and top-surface estimators",weight="bold",fontsize=14)
    save(fig,out/"localization.png")

    r=fixed[-1]
    fig=plt.figure(figsize=(12,4.2),layout="constrained")
    for i,(name,c) in enumerate(r["samples"].items()):
        ax=fig.add_subplot(1,3,i+1,projection="3d");plot_cloud(ax,c)
        ax.set_title(f"{name.upper()} | {len(c):,} points")
    fig.suptitle("Shifted scene | Spatial distribution after sampling",weight="bold",fontsize=14)
    save(fig,out/"sampling_clouds.png")
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    for i,r in enumerate(fixed):
        for j,(method,label,color) in enumerate(zip(("random","voxel","fps"),("Random","Voxel","FPS"),("#a87535","#466b99","#048678"))):
            row=next(a for a in sampling if a["observation"]==r["name"] and a["method"]==method)
            x=i+(j-1)*.24
            axes[0].bar(x,row["sampled_points"],width=.22,label=label if i==0 else None,color=color)
            axes[1].bar(x,row["coverage_p95_mm"],width=.22,color=color)
    for ax,label in zip(axes,("Retained points","95th percentile nearest distance (mm)")):
        ax.set_xticks(range(3),[r["name"].capitalize() for r in fixed]);ax.set_ylabel(label);ax.grid(axis="y",alpha=.2)
    axes[0].set_ylim(0,3500)
    axes[0].legend(ncol=3,frameon=False,fontsize=9)
    fig.suptitle("Sampling trade-off | Compression and geometric coverage",weight="bold",fontsize=14)
    save(fig,out/"sampling.png")

    fig,axes=plt.subplots(2,4,figsize=(13,5.4),layout="constrained")
    for i,r in enumerate(wrists):
        for j,key in enumerate(("external_rgb","rgb")):
            axes[j,i].imshow(r[key]);axes[j,i].set_xticks([]);axes[j,i].set_yticks([])
            for spine in axes[j,i].spines.values(): spine.set_visible(False)
            if i==0: axes[j,i].set_ylabel(("External","Wrist")[j],weight="bold")
            if j==0:axes[j,i].set_title(r["name"])
    fig.suptitle("External and wrist camera observations | Four recorded stages",weight="bold",fontsize=15)
    save(fig,out/"wrist_views.png")

    fig,axes=plt.subplots(1,2,figsize=(11,5),layout="constrained")
    tcp=np.stack([r["tcp"] for r in wrists])*1000
    cam=np.stack([r["camera"] for r in wrists])*1000
    for ax,dims in zip(axes,((1,2),(0,1))):
        a,b=dims
        ax.plot(tcp[:,a],tcp[:,b],"o",color="#466b99",label="TCP")
        ax.plot(cam[:,a],cam[:,b],"o",color="#048678",label="Camera")
        for i,r in enumerate(wrists):
            ax.plot([tcp[i,a],cam[i,a]],[tcp[i,b],cam[i,b]],color="#999",lw=1.2)
            forward=-r["rotation"][:,2]*45
            ax.quiver(cam[i,a],cam[i,b],forward[a],forward[b],angles="xy",scale_units="xy",
                      scale=1,color="#048678",width=.006)
            ax.annotate(str(i+1),(cam[i,a],cam[i,b]),xytext=(5,5) if i!=3 else (-15,-13),textcoords="offset points",
                        fontsize=10,weight="bold")
        ax.set(xlabel=f"{'XYZ'[a]} (mm)",ylabel=f"{'XYZ'[b]} (mm)")
        ax.set_aspect("equal",adjustable="datalim");ax.margins(.22);ax.grid(alpha=.2)
    axes[0].legend(frameon=False,loc="upper left")
    fig.suptitle("Wrist mount | Four TCP and camera poses (forward axes in teal)",weight="bold")
    fig.supxlabel("1 Initial   |   2 Pre-grasp   |   3 Transport   |   4 Final",fontsize=11)
    save(fig,out/"wrist_transforms.png")

#################################################################################
#
#   Batch generate two beam images and corresponding dislocation binary mask from Numodis simulations
#
#
###################################################################



from lxml import etree as ET
import random
import subprocess
import vtk
import numpy as np
from vtk.util.numpy_support import vtk_to_numpy
import time
import os
import glob
from PIL import Image
import shutil
from hw_numodis_interp_generator import start
import itertools
import matplotlib.pyplot as plt


# define folder; output in tmpdir

dir = "/users/m25040/m25040mmpf"
dir_tmp = "/tmpdir/m25040mmpf"
sub_dir="generator"
dir_s=dir_tmp+'/'+sub_dir+"/output"


# Dimensions of the simulation box
size = 10000
xmin, xmax = -size, size
ymin, ymax = -size, size
zmin, zmax = -size, size

# Definition of the slice
xcmin,xcmax,ycmin,ycmax,zcmin,zcmax = -size,size,-size,size,-1000,1000

# Resolution of the distortion grid, should match with the cutoff
Nx,Ny,Nz= 500,500,100

# Length and radii of sources/loops
length = 1400
rmin,rmax = 1000,2000

# Number of iterations
count = 50

#Pyplot figure to save image at Nx x Ny without borders
fig=plt.figure(dpi=100)
fig.set_size_inches(Nx/100, Ny/100, forward=True)
fig.subplots_adjust(bottom = 0)
fig.subplots_adjust(top = 1)
fig.subplots_adjust(right = 1)
fig.subplots_adjust(left = 0)

#Iterations
for j in range(0,count):
    print("=========================")
    print("Loop:", str(j))
    print("=========================")
    s = time.time()
    fig.clf()

    # Create empty graph.xml
    root = ET.Element("root")
    nano = ET.SubElement(root, "nanostructure")
    f = open(dir+'/'+sub_dir+"/graph.xml", 'wb')

    #Definition of orientation. Should fit in the standard triangle
    phi1=np.around(random.choice(range(0,30))*np.pi/180,decimals=3)
    phi=np.around(random.choice(range(0,55))*np.pi/180,decimals=3)
    phi2=-np.around(random.choice(range(0,45))*np.pi/180,decimals=3)

    #Update of micro.xml with Euler angles
    micro_tree = ET.ElementTree()
    micro_tree.parse(dir+'/'+sub_dir+"/micro.xml")
    root_micro=micro_tree.getroot()
    root_micro[0][0][1].set("phi1", str(phi1))
    root_micro[0][0][1].set("PHI", str(phi))
    root_micro[0][0][1].set("phi2", str(phi2))
    micro_tree.write(dir+'/'+sub_dir+"/micro.xml",xml_declaration=True, encoding='UTF-8')

    #Number of objects in the box
    num = random.randrange(30)+5
    print("Number of object:", num)

    # Sources and loops with 1/2<111>{110} slip in BCC
    source_list=["FrankRead_screw", "FrankRead_edge"]*2
    loop_list=["GlissileLoop"]*2
    slip_list=[['1','1','0'],['-1','1','0'],['0','1','1'],['0','-1','1'],['-1','0','1'],['1','0','1']]
    burgers_list=[[['-1','1','1'],['-1','1','-1']],[['1','1','1'],['1','1','-1']],[['1','1','-1'],['-1','1','-1']],[['1','1','1'],['-1','1','1']],[['1','1','1'],['1','-1','1']],[['1','1','-1'],['1','-1','-1']]]

    # Random generation of sources and loop positions and b/n
    for  i in range(0,num):
        name=random.choice(source_list+loop_list)
        ind = random.choice(range(len(slip_list)))
        plane=slip_list[ind]
        indb = random.choice(range(len(burgers_list[ind])))
        b=burgers_list[ind][indb]
        h,k,l = plane[0],plane[1],plane[2]
        bh, bk, bl = b[0],b[1],b[2]
        # avoid placing out of the box
        cx= str(random.choice(range(xmin+length,xmax-length)))
        cy= str(random.choice(range(ymin+length,ymax-length)))
        cz= str(random.choice(range(zmin+length,zcmin-length) and range(zcmax+length,zmax-length))) #avoid placing FR source in the slice (not realistic)
        if name in source_list:
            obj = ET.SubElement(nano, "object", name=name, h=h, k=k, l=l,   bh=bh ,bk=bk,  bl=bl ,cx=cx ,cy=cy, cz=cz ,length=str(length))

        if name in loop_list:
            radius = random.choice(range(rmin,rmax))
            cx= str(random.choice(range(xmin+radius,xmax-radius)))
            cy= str(random.choice(range(ymin+radius,ymax-radius)))
            cz= str(random.choice(range(zmin+radius,zmax-radius)))
            obj = ET.SubElement(nano, "object", name=name, h=h, k=k, l=l,   bh=bh ,bk=bk,  bl=bl ,cx=cx ,cy=cy, cz=cz, radius=str(radius), nsides='42')

    # Write graph.xml
    tree = ET.ElementTree(root)
    tree.write(f,pretty_print=True)
    f.close()
    # Remove existing result files
    shutil.rmtree(dir+'/'+sub_dir+'/res3')

    #Call numodis
    subprocess.call([dir+"/NUMODIS_2Juin2025/NUMODIS/build/numodis.exe", "-f", dir+'/'+sub_dir+'/data_files.xml'],stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT)

    # Write simul(j).txt file to record graph config
    tree = ET.parse(dir+'/'+sub_dir+"/graph.xml")
    notags = ET.tostring(tree.getroot(), encoding = 'utf8', method = "xml", xml_declaration = False).decode('utf8')
    fd = open(dir_s+'/simul/simu_'+str(j)+'.txt','w')
    fd.write(notags+'\n')

    # Move VTK and VTR files to tmpdir: 2 files each at two different timesteps
    for k in range(1,3):
        p=subprocess.call([ "mv", dir+'/'+sub_dir+"/res3/DDD_"+f'{1*k:04}'+".vtk", dir_tmp+'/'+sub_dir+"/VTK/DDD_"+str(j)+"_"+str(k)+".vtk"])
        pd=subprocess.call([ "mv", dir+'/'+sub_dir+"/res3/DISTORTION_"+f'{500*k:04}'+".vtr", dir_tmp+'/'+sub_dir+"/VTK/DISTORTION_"+str(j)+"_"+str(k)+".vtr"])

        # Test if numodis crash, if not compute image
        if p == 0:
            filePath = dir_tmp+'/'+sub_dir+"/VTK/DISTORTION_"+str(j)+"_"+str(k)+".vtr"

            # Compute 4 images for a given configuration (should produce 4 images x 2 configurations x count iterations)
            for l in range(0,7):
                #gXig=random.choice([[2,2,2],[2,2,2],[2,0,0],[3,1,0],[2,0,0],[2,0,0],[2,0,0]])   # diffraction vector choice
                gXig=[2,0,0]
                Xig=random.choice(range(620,720))*(random.random()+1.5)
                w = random.choice(range(150,250))/100
                #sg=random.choice(range(100,700))                      # excitation error range
                #if gXig==[2,2,2]:
                #    Xig=random.choice(range(1300,1400))*(random.random()+1.5)                     # Xig range for a given configuration
                #    w = random.choice(range(50,300))/100

                #if gXig==[2,0,0] :
                #    Xig=random.choice(range(620,720))*(random.random()+1.5)
                    #sg=int(np.random.choice([random.choice(range(100,600)),random.choice(range(2000,3000))], p=[0.6,0.4]))
                #    w = random.choice(range(50,100))/100

                #if gXig==[3,1,0]:
                #    Xig=random.choice(range(1000,1200))*(random.random()+1.5)
                #    w = random.choice(range(50,300))/100

                #w=sg*Xig*1e-5           # w input

                # Random choice of g considering permutations and sign
                g_list=random.choice(list(itertools.permutations(gXig)))
                g=np.multiply([(-1)**random.randint(0,1) for i in g_list],g_list)

                # Output image file
                out=dir_s+'/simul/image_'+str(j)+"_"+str(k)+"_"+str(l)+'_disloc.png'

                # Write simul text file with simulation parameters below the graph configuration
                fd.write(str(j)+','+str(k)+','+str(l)+','+str(int(g[0]))+','+str(int(g[1]))+','+str(int(g[2]))+','+str(np.round(Xig,decimals=2))+','+str(np.round(w,decimals=4))+','+str(phi1)+','+str(phi)+','+str(phi2)+"\n")

                s2=time.time()
                # Compute image by call hw_numodis_interp_generator.py
                print("Image " + str(l) + " simulation")
                i_s=start(filePath, Xig,w,g,Nx,Ny,Nz,phi1*180/np.pi,phi*180/np.pi,phi2*180/np.pi,out)
                print("Image processing time: ", time.time()-s2)

                #Test if the VTR file do not contain object (field =0 everywhere). If so escape from the loop
                if i_s==0:
                    break

            # Else produce mask. View vtk along z direction, no perspective, in the sliced region (clipper)
            if i_s==1:
                filePath_vtk = dir_tmp+'/'+sub_dir+"/VTK/DDD_"+str(j)+"_"+str(k)+".vtk"
                filePathTopo = dir+'/'+sub_dir+"/res3/topology.vtk"
                reader = vtk.vtkDataSetReader()
                reader.SetFileName(filePath_vtk)
                reader.ReadAllScalarsOn()
                reader.ReadAllColorScalarsOn()
                reader.ReadAllNormalsOn()
                reader.ReadAllTCoordsOn()
                reader.ReadAllVectorsOn()
                reader.SetScalarsName("Ledge")
                reader.Update()

                vtkdata = reader.GetOutput()
                readerT = vtk.vtkDataSetReader()
                readerT.SetFileName(filePathTopo)
                readerT.ReadAllScalarsOn()
                readerT.ReadAllColorScalarsOn()
                readerT.ReadAllNormalsOn()
                readerT.ReadAllTCoordsOn()
                readerT.ReadAllVectorsOn()
                readerT.Update()

                tubeFilter = vtk.vtkTubeFilter()
                tubeFilter.SetInputConnection(reader.GetOutputPort())
                #Choose tube radius to output mask with desired dislocation width
                tubeFilter.SetRadius(20)
                tubeFilter.SetNumberOfSides(50)
                tubeFilter.Update()

                tubeMapper = vtk.vtkPolyDataMapper()
                tubeMapper.SetInputConnection(tubeFilter.GetOutputPort())
                tubeMapper.ScalarVisibilityOn()
                tubeMapper.Update()

                clipper = vtk.vtkBoxClipDataSet()
                clipper.SetInputConnection(tubeFilter.GetOutputPort())
                clipper.SetBoxClip(xcmin,xcmax,ycmin,ycmax,zcmin,zcmax)
                clipper.GenerateClippedOutputOn()
                clipper.Update()

                clipperMapper = vtk.vtkDataSetMapper()
                clipperMapper.SetInputConnection(clipper.GetOutputPort())
                clipperMapper.ScalarVisibilityOn()
                clipperMapper.Update()

                mapper = vtk.vtkPolyDataMapper()
                mapper.SetInputConnection(readerT.GetOutputPort())
                mapper.ScalarVisibilityOff()
                mapper.Update()

                actorT = vtk.vtkActor()
                actorT.SetMapper(mapper)
                actorT.GetProperty().SetOpacity(0)

                tubeActor = vtk.vtkActor()
                tubeActor.SetMapper(tubeMapper)
                tubeActor.GetProperty().SetOpacity(1)

                clipperActor = vtk.vtkActor()
                clipperActor.SetMapper(clipperMapper)
                clipperActor.GetProperty().SetOpacity(1)


                ren = vtk.vtkRenderer()
                ren.RemoveViewProp(clipperActor)
                ren.AddActor(clipperActor)

                ren.AddActor(actorT)
                ren.SetBackground(0,0,0)
                ren.GetActiveCamera().SetPosition(0, 0, 1)

                ren.GetActiveCamera().ParallelProjectionOn()
                ren.GetActiveCamera().SetParallelScale(1)
                ren.ResetCamera()
                #bounds=clipperActor.GetBounds()
                ren.GetActiveCamera().SetParallelScale(0.5*(ycmax  - ycmin))
                renwin = vtk.vtkRenderWindow()
                renwin.AddRenderer(ren)
                renwin.SetWindowName("Test")
                #Set proper mask dimension
                r=(xcmax-xcmin)/Nx
                renwin.SetSize(int(np.round((xcmax - xcmin)/r)), int(np.round((ycmax - ycmin)/r)))
                renwin.Render()
                w2if = vtk.vtkWindowToImageFilter()
                w2if.SetInput(renwin)
                w2if.SetInputBufferTypeToRGB()
                w2if.ReadFrontBufferOff()
                w2if.Update()
                writer = vtk.vtkPNGWriter()
                writer.SetFileName(dir_s+'/test-'+str(j)+'_'+str(k)+'.png')
                writer.SetInputConnection(w2if.GetOutputPort())
                writer.Write()
                print("Processing time: ", time.time()-s)
        else:
            print("Error")
            break
    fd.close()

import os
import cv2
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import clip
import math
from PIL import Image
# local libs
from model.udepth import *
from utils.data import *
from utils.utils import *
from CPD.sod_mask import get_sod_mask



def get_contour_video(img):
    imgGray = cv2.cvtColor(cv2.imread('masks.png'), cv2.COLOR_RGB2GRAY)
    ImgThresh = cv2.threshold(imgGray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    ImgThreshDilation = cv2.dilate(ImgThresh,(3,3),iterations = 2)
    imgEdges = cv2.Canny(ImgThreshDilation,100,200)
    contours_1,hierarchy_1 =cv2.findContours(imgEdges,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    bbox_contour_1 = []
    for cont in contours_1:
        area=cv2.contourArea(cont)
        #print(area)
        if area>10:
            x,y,w,h = cv2.boundingRect(cont)
            bbox_contour_1.append([x,y,w,h])
    return bbox_contour_1

def get_contour(path):
    imgGray = cv2.cvtColor(cv2.imread(os.path.join("./data/masks",path)), cv2.COLOR_BGR2GRAY)
    ImgThresh = cv2.threshold(imgGray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    ImgThreshDilation = cv2.dilate(ImgThresh,(3,3),iterations = 2)
    imgEdges = cv2.Canny(ImgThreshDilation,100,200)
    contours_1,hierarchy_1 =cv2.findContours(imgEdges,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    bbox_contour_1 = []
    for cont in contours_1:
        area=cv2.contourArea(cont)
        #print(area)
        if area>10:
            x,y,w,h = cv2.boundingRect(cont)
            bbox_contour_1.append([x,y,w,h])
    return bbox_contour_1

def get_clip_class_video(img,bbox_list,token_list):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    #img = cv2.resize(cv2.imread(os.path.join("./data/imgs",path)),(320,240))
    #class_bbox_list = []
    bbox_belongs = []
    bbox_trash = []
    for box in bbox_list:
        x,y,w,h = box
        cropped_image = img[y:y+h, x:x+w]
        cv2.imwrite("temp.png",cropped_image)
            
        image = preprocess(Image.open("temp.png")).unsqueeze(0).to(device)
        text = clip.tokenize(token_list).to(device)

        with torch.no_grad():
            image_features = model.encode_image(image)
            text_features = model.encode_text(text)

            logits_per_image, logits_per_text = model(image, text)
            probs = logits_per_image.softmax(dim=-1).cpu().numpy()

        prob_trash = 0
        for i in range(0,4):
            prob_trash += probs[0][i]
        prob_belongs = 0
        for i in range(4,8):
            prob_belongs += probs[0][i]
        class_bbox = 'belongs'
        if prob_trash>prob_belongs:
            class_bbox = 'trash'
            bbox_trash.append(box)
        else:
            bbox_belongs.append(box)
        print(class_bbox)
    return bbox_trash,bbox_belongs

def get_clip_class(path,bbox_list,token_list):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    img = cv2.resize(cv2.imread(os.path.join("./data/imgs",path)),(320,240))
    #class_bbox_list = []
    for box in bbox_list:
        x,y,w,h = box
        cropped_image = img[y:y+h, x:x+w]
        cv2.imwrite("temp.png",cropped_image)
            
        image = preprocess(Image.open("temp.png")).unsqueeze(0).to(device)
        text = clip.tokenize(token_list).to(device)

        with torch.no_grad():
            image_features = model.encode_image(image)
            text_features = model.encode_text(text)

            logits_per_image, logits_per_text = model(image, text)
            probs = logits_per_image.softmax(dim=-1).cpu().numpy()

        prob_trash = 0
        bbox_belongs_1 = []
        bbox_trash_1 = []
        for i in range(0,4):
            prob_trash += probs[0][i]
        prob_belongs = 0
        for i in range(4,8):
            prob_belongs += probs[0][i]
        class_bbox = 'belongs'
        if prob_trash>prob_belongs:
            class_bbox = 'trash'
            bbox_trash_1.append(box)
        else:
            bbox_belongs_1.append(box)
        print(class_bbox)
    return bbox_trash_1,bbox_belongs_1

def get_depth_video(image):
    """Generate depth map"""
    # Prepare SOD mask
    mask = np.array(get_sod_mask(image))
    plt.imsave("masks.png",mask)
    #plt.imsave("temp.png",mask)
    # Convert RGB color space into RMI input space if needed
    if args.use_RMI:
        image = RGB_to_RMI(image)
    # Prepare data
    image_tensor = totensor(image).unsqueeze(0)
    input_img = torch.autograd.Variable(image_tensor.to(device=device))
    # Generate depth map
    _,out=net(input_img)
    # Apply guidedfilter to depth map
    result = output_result(out, mask)

    return result

def get_depth(image,path):
    """Generate depth map"""
    # Prepare SOD mask
    mask = np.array(get_sod_mask(image))
    plt.imsave(os.path.join("./data/masks",path),mask)
    #plt.imsave("temp.png",mask)
    # Convert RGB color space into RMI input space if needed
    if args.use_RMI:
        image = RGB_to_RMI(image)
    # Prepare data
    image_tensor = totensor(image).unsqueeze(0)
    input_img = torch.autograd.Variable(image_tensor.to(device=device))
    # Generate depth map
    _,out=net(input_img)
    # Apply guidedfilter to depth map
    result = output_result(out, mask)

    return result

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--loc_img", type=str, default="./data/imgs/GH012609_1frame_60.png")
    parser.add_argument("--loc_folder", type=str, default="./data/imgs")
    parser.add_argument("--loc_video", type=str, default="./data/Pool/GX010038.MP4")
    parser.add_argument("--model_RMI_path", type=str, default="./saved_model/model_RMI.pth")
    parser.add_argument("--model_RGB_path", type=str, default="./saved_model/model_RGB.pth")
    parser.add_argument("--use_RMI", action='store_true')
    parser.add_argument("--data_type", type=str, default="video", choices = ["image", "folder", "video"])
    args = parser.parse_args()

    # Define input space
    image_space = "RMI" if args.use_RMI else "RGB"

    # Create output folder if not exist 
    #output_folder = './data/output/inference/%s/' % (image_space)
    output_folder = './data/output/inference/%s/' % (image_space)
    if not os.path.exists(output_folder): 
        os.makedirs(output_folder)

    # Use cuda 
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    token_list = ["plastic object","marine debris","deformed object","eroded trash","plant","marine animal","coral reef","diver"]      
    # Load specific model
    model_path = args.model_RMI_path if args.use_RMI else args.model_RGB_path
    net = UDepth.build(n_bins=80, min_val=0.001, max_val=1, norm="linear")
    net.load_state_dict(torch.load(model_path))
    print("Model loaded: UDepth")

    net = net.to(device=device)
    net.eval()

    # Load data for image data type
    if args.data_type == "image":
        img_fn = args.loc_img.split("/")[-1]
        # Load data
        image = Image.open(args.loc_img)
        # Generate depth map
        result = get_depth(image,img_fn)
        bbox_list = get_contour(img_fn)
        #temp_belongs = []
        bbox_trash,bbox_belongs = get_clip_class(img_fn,bbox_list,token_list)
        #result_gray = cv2.cvtColor(result,cv2.COLOR_RGB2GRAY)
        scene = ''
        #print(bbox_belongs)
        #print(bbox_trash)
        if len(bbox_trash)>0 and len(bbox_belongs)>0:
            dist = []
            dist_depth = []
            for tr in bbox_trash:
                for bl in bbox_belongs:
                    d = math.sqrt((tr[0]+(tr[2]/2)-bl[0]-(bl[2]/2))**2+(tr[1]+(tr[3]/2)-bl[1]-(bl[3]/2))**2)
                    d_depth = abs(result[tr[1]+int(tr[3]/2)][tr[0]+int(tr[2]/2)] - result[bl[1]+int(bl[3]/2)][bl[0]+int(bl[2]/2)])
                    dist.append(d)
                    dist_depth.append(d_depth)
            min_d = min(dist)
            #temp = [class_im, min_d, dist_depth[dist.index(min_d)]]
            #print(temp)
            #decision_list.append(temp)
            min_depth = dist_depth[dist.index(min_d)]
            if min_d>=80 and min_depth>=150:
                scene = "safe"
                #temp_belongs.append()

        elif len(bbox_trash)==0:
            scene = 'unsafe'
        elif len(bbox_belongs)==0:
            scene = 'safe'
        image_cv = cv2.cvtColor(cv2.resize(cv2.imread(os.path.join("./data/imgs",img_fn)),(320,240)),cv2.COLOR_BGR2RGB)
        if scene == 'unsafe':
            cv2.putText(image_cv,'Scene unsafe', (0,238), cv2.FONT_HERSHEY_SIMPLEX, 1,(255,0,0),1,2)
        elif scene == 'safe':
            cv2.putText(image_cv,'Scene safe', (0,238), cv2.FONT_HERSHEY_SIMPLEX, 1,(0,255,0),1,2)
            for b in bbox_trash:
                x,y,w,h = b
                cv2.rectangle(image_cv,(x,y),(x+w,y+h),(0,255,0),2)
        # Save result
        plt.imsave(os.path.join(output_folder, img_fn), image_cv)
    
    # Load data for folder data type
    if args.data_type == "folder":
        # Inferencing loop
        for img_fn in os.listdir(args.loc_folder):
            # Load data
            img_path = os.path.join(args.loc_folder, img_fn)
            image = Image.open(img_path)
            # Generate depth map
            result,mask = get_depth(image,img_fn)
            # Save result
            plt.imsave(os.path.join(output_folder, img_fn), result, cmap='inferno')
        print("Total images: {0}\n".format(len(os.listdir(args.loc_folder))))
    
    # Load data for video data type
    if args.data_type == "video":
        # Create output folder for results of video frames
        #video_folder = os.path.join(output_folder, args.loc_video.split("/")[-1].split(".")[0])
        #os.makedirs(video_folder)
        #print('here1')
        # Load the video
        vidObj = cv2.VideoCapture(args.loc_video)
        #print('here2')
        out_video_name = args.loc_video.split("/")[-1].replace(".", "_out.")
        success = True
        num = 1
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter('video.mp4',fourcc,20,(320,240), True)
        # token_list = ["plastic object","marine debris","deformed object","eroded trash","plant","marine animal","coral reef","diver"]      
        # Convert video into image frames and inference
        while(success):
            # Get image frame
            success, image = vidObj.read()
            #print(success)
            if success:
                img_input = cv2.resize(image,(320,240))
                image_rgb = cv2.cvtColor(img_input, cv2.COLOR_BGR2RGB)
                # Generate depth map
                result = get_depth_video(Image.fromarray(image_rgb)) / 255
                bbox_list = get_contour_video(image_rgb)
                bbox_trash,bbox_belongs = get_clip_class_video(image_rgb,bbox_list,token_list)
                scene = ''
                if len(bbox_trash)>0 and len(bbox_belongs)>0:
                    dist = []
                    dist_depth = []
                    for tr in bbox_trash:
                        for bl in bbox_belongs:
                            d = math.sqrt((tr[0]+(tr[2]/2)-bl[0]-(bl[2]/2))**2+(tr[1]+(tr[3]/2)-bl[1]-(bl[3]/2))**2)
                            d_depth = abs(result[tr[1]+int(tr[3]/2)][tr[0]+int(tr[2]/2)] - result[bl[1]+int(bl[3]/2)][bl[0]+int(bl[2]/2)])
                            dist.append(d)
                            dist_depth.append(d_depth)
                    min_d = min(dist)
                    min_depth = dist_depth[dist.index(min_d)]
                    if min_d>=80 and min_depth>=150:
                        scene = "safe"
                
                elif len(bbox_trash)==0:
                    scene = 'unsafe'
                elif len(bbox_belongs)==0:
                    scene = 'safe'
                #image_cv = cv2.cvtColor(cv2.resize(cv2.imread(os.path.join("./data/imgs",img_fn)),(320,240)),cv2.COLOR_BGR2RGB)
                if scene == 'unsafe':
                    cv2.putText(img_input,'Scene unsafe', (0,238), cv2.FONT_HERSHEY_SIMPLEX, 1,(255,0,0),1,2)
                elif scene == 'safe':
                    cv2.putText(img_input,'Scene safe', (0,238), cv2.FONT_HERSHEY_SIMPLEX, 1,(0,255,0),2,2)
                    for b in bbox_trash:
                        x,y,w,h = b
                        cv2.rectangle(img_input,(x,y),(x+w,y+h),(0,255,0),2)

                out.write(img_input)
        cv2.destroyAllWindows()
        out.release()
                # Save result
                #plt.imsave(os.path.join(video_folder, "frame_{0}.jpg".format(num)), result, cmap='inferno')
                #num+=1
    
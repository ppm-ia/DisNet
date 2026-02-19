import numpy as np
from ops import *
from ops_disloc import *

import random

class DislocsPolicy_CTA(object):
    
    def __init__(self, fillcolor=(128, 128, 128)):
        
        magnitude1 = random.randint(0,9)
        
        self.policies = [
            
            # Weak DA
            SubPolicyDisloc_CTA(0.4, "Cutout", magnitude1, 1, "Equality", 0, fillcolor),
            SubPolicyDisloc_CTA(0.4, "Rescale", magnitude1, 1, "Equality", 0, fillcolor), 
            SubPolicyDisloc_CTA(0.4, "Brightness", magnitude1, 1, "Equality", 0, fillcolor),
            #SubPolicyDisloc_CTA(0.4, "Contrast", 0, 1, "Equality", 0, fillcolor),
            #SubPolicyDisloc_CTA(0.4, "Equalize", 0, 1, "Equality", 0, fillcolor),
            #SubPolicyDisloc_CTA(0.4, "Invert", 0, 1, "Equality", 0, fillcolor),
            
            # Strong DA
            SubPolicyDisloc_CTA(0.4, "Gradient", 0, 1, "Equality", 0, fillcolor), 
            SubPolicyDisloc_CTA(0.4, "Median_blur", 0, 1, "Equality", 0, fillcolor),            
            SubPolicyDisloc_CTA(0.4, "GaussianBlur", 0, 1, "Equality", 0, fillcolor),            
            SubPolicyDisloc_CTA(0.4, "Blur", 0, 1, "Equality", 0, fillcolor),      
            SubPolicyDisloc_CTA(0.4, "Opening", 0, 1, "Equality", 0, fillcolor),            
            SubPolicyDisloc_CTA(0.4, "Closing", 0, 1, "Equality", 0, fillcolor),            
            SubPolicyDisloc_CTA(0.4, "Erosion", 0,1, "Equality", 0, fillcolor),            
            SubPolicyDisloc_CTA(0.4, "Dilatation", 0, 1, "Equality", 0, fillcolor),
            SubPolicyDisloc_CTA(0.4, "Dst", 0, 1, "Equality", 0, fillcolor),
            SubPolicyDisloc_CTA(0.4, "Poisson", 0, 1, "Equality", 0, fillcolor),  
                     
            
        ]

    def __call__(self, image=None, segmentation_maps=None):
        policy_idx = random.randint(0, len(self.policies) - 1)
        return self.policies[policy_idx](image=image, segmentation_maps=segmentation_maps)

    def __repr__(self):
        return "AutoAugment Disloc Policy"
        
class SubPolicyDisloc_CTA(object):
    def __init__(self, p1, operation1, magnitude_idx1, p2, operation2, magnitude_idx2, fillcolor=(128, 128, 128)):
        ranges = {
            "Equality": [0] * 10,
            "Equalize": [0] * 10,
            "Contrast": [0] * 10,
            "Invert": [0] * 10,
            "Cutout": [0.5, 0.5, 0.5, 0.5, 0.5, 0.3, 0.3, 0.3, 0.3, 0.3],
            "Rescale": [0.25, 0.25, 0.10, 0.10, 0.75, 0.75, 0.45, 0.45, 0.8, 0.8],
            "Brightness": [30, 30, 30, 30, 30, -30, -30, -30, -30, -30],
            
            "Gradient": [5] * 10,
            "Blur": [0] * 10,
            "GaussianBlur" : [0] * 10,
            "Median_blur" : [5] * 10,
            "Opening": [0] * 10, 
            "Closing": [0] * 10,
            "Erosion": [0] * 10,
            "Dilatation": [0] * 10,
            "Dst": [0] * 10,
            "Equality": [0] * 10, 
            "Poisson": [0] * 10,
        }

        func = {
            "Equality": Equality(),
            "Equalize": Equalize(),
            "Contrast": Contrast(),
            "Invert": Invert(),
            "Brightness": Brightness(),
            "Cutout": Cutout(),
            "Rescale": Rescale(),
            
            "Blur": Blur(),
            "GaussianBlur": GaussianBlur(),
            "Median_blur": Median_blur(),
            "Gradient": Gradient(),
            "Opening": Opening(), 
            "Closing": Closing(),
            "Erosion": Erosion(),
            "Dilatation": Dilatation(),
            "Dst": Dst(),
            "Poisson": Poisson(),
            "Equality": Equality(),
        }

        self.p1 = p1
        self.operation1 = func[operation1]
        self.name_operation1 = operation1
        self.magnitude1 = ranges[operation1][magnitude_idx1]
        self.p2 = p2
        self.operation2 = func[operation2]
        self.name_operation2 = operation2
        self.magnitude2 = ranges[operation2][magnitude_idx2]

    def __call__(self, image=None, segmentation_maps=None):

        if random.random() < self.p1:
            image, segmentation_maps = self.operation1(image, segmentation_maps, self.magnitude1)
           
        if random.random() < self.p2:
            image, segmentation_maps = self.operation2(image, segmentation_maps, self.magnitude2)
            
        return image, segmentation_maps


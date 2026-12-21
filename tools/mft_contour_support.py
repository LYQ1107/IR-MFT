"""Current-frame localized contour support. No labels or track state."""
import cv2
import numpy as np


def patches(image, boxes):
    """Sample a fixed central ROI and its surround without resizing the frame."""
    if not len(boxes):
        return np.empty((0,24,24),np.float32)
    xy = np.asarray(boxes,np.float32)
    center = (xy[:,2:]+xy[:,:2])*.5
    size = (xy[:,2:]-xy[:,:2]).clip(min=1)
    ticks = (np.arange(24,dtype=np.float32)-11.5)/16
    maps = center[:,:,None]+size[:,:,None]*ticks
    x,y = np.broadcast_arrays(maps[:,0,None,:],maps[:,1,:,None])
    values = cv2.remap(image,x.reshape(-1,24),y.reshape(-1,24),cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
    return values.reshape(-1,24,24).astype(np.float32)


def support(p):
    # Opposite-polarity steps on both sides reject a one-sided light gradient.
    def paired(a):
        inner = a[:,7:17,8:16].mean(2)
        left = inner-a[:,7:17,:4].mean(2)
        right = inner-a[:,7:17,-4:].mean(2)
        agreement = np.where(left*right>0,np.minimum(abs(left),abs(right)),0)
        return agreement.mean(1)
    signal = np.maximum(paired(p),paired(p.transpose(0,2,1)))
    noise = p.std((1,2))
    return signal/(signal+noise+4)


def score(rgb_support, auxiliary_support=None):
    if auxiliary_support is None:
        return rgb_support.copy()
    return rgb_support + (1-rgb_support)*np.maximum(auxiliary_support-rgb_support,0)


def views(bgr,ir,boxes):
    gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    y = support(patches(gray,boxes))
    channels = np.stack([support(patches(bgr[:,:,i],boxes)) for i in range(3)])
    base = channels.mean(0)
    result = dict(rgb=score(base),repeat=score(base,base),gray=score(base,y),missing=score(base,None))
    if ir is None:
        result['paired'] = result['missing']
        return result
    if ir.shape != gray.shape or ir.dtype != np.uint8:
        raise ValueError('Require registered scalar uint8 IR')
    shifted = np.roll(ir,(ir.shape[0]//4,ir.shape[1]//4),(0,1))
    for name,image in [('paired',ir),('roll',shifted)]:
        result[name] = score(base,support(patches(image,boxes)))
    return result

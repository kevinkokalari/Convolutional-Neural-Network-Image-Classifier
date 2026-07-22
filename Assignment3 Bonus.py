import torch, pickle, copy
import matplotlib.pyplot as plt
import numpy as np
from torch_gradient_computations import *
import time



def plotCosts(train_costs, val_costs, train_losses, val_losses, train_accs, val_accs, x_axis = None, title=""):
    if x_axis == None:
        epochs = range(0, len(train_costs))
    else:
        epochs = x_axis
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    # Cost plot
    axes[0].plot(epochs, train_costs, 'g', label='Training cost')
    axes[0].plot(epochs, val_costs, 'r', label='Validation cost')
    if x_axis == None:
        axes[0].set_xlabel('Epoch')
        axes[0].set_xlim(0, len(train_costs))
    else: 
        axes[0].set_xlabel('Update step')
        axes[0].set_xlim(0, epochs[-1])
    axes[0].set_ylabel('Cost')
    axes[0].set_title('Cost')
    axes[0].legend()
    

    # Loss plot
    axes[1].plot(epochs, train_losses, 'g', label='Training loss')
    axes[1].plot(epochs, val_losses, 'r', label='Validation loss')
    if x_axis == None:
        axes[1].set_xlabel('Epoch')
        axes[1].set_xlim(0, len(train_losses))
    else: 
        axes[1].set_xlabel('Update step')
        axes[1].set_xlim(0, epochs[-1])
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Loss')
    axes[1].legend()


    axes[2].plot(epochs, train_accs, 'g', label='Training accuracy')
    axes[2].plot(epochs, val_accs, 'r', label='Validation accuracy')
    if x_axis == None:
        axes[2].set_xlabel('Epoch')
        axes[2].set_xlim(0, len(train_accs))
    else: 
        axes[2].set_xlabel('Update step')
        axes[2].set_xlim(0, epochs[-1])
    axes[2].set_ylabel('Accuracy')
    axes[2].set_title('Accuracy')
    axes[2].legend()
        

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def loadBatch(cifar_dir: str = "./Datasets/", batch: str = "test_batch", filename:str = "a") -> list[np.matrix, np.matrix, list]:
    # Load a batch of training data

    with open(cifar_dir + batch, "rb") as f:
        d = pickle.load(f, encoding="bytes")
        f.close()
    
    X = d[b"data"].astype(np.float64) / 255.0 # Converts all to a value: [0,1]
    X = X.transpose()
    y = d[b"labels"]
    Y = np.zeros(shape=(len(y), max(y)+1))
    for i in range(len(y)):
        Y[i, y[i]] = 1 # set in row i, with col index being labels value to 1

    print("---------Data Loaded!---------")
    print("X shape:", X.shape)
    print("Y shape:", Y.shape)
    print("y shape:", f"({str(len(y))}, 1)")
    print("------------------------------\n")
    return [X, Y.transpose(), y]


def normalize(X):
    d = X.shape[0]
    mean_X = np.mean(X, axis=1).reshape(d, 1)
    std_X = np.std(X, axis=1).reshape(d, 1)
    return (X - mean_X) / (std_X + 1e-8), mean_X, std_X


def applyNormalization(X, mean_X, std_X):
    return (X - mean_X) / (std_X + 1e-8) # div 0 issue otherwise!



def softmax(score: np.array) -> np.array:
    return np.exp(score) /  np.sum(np.exp(score), axis=0) #!!!: 1.transpose * exp(score) = sum(exp(score))



def computeLoss(P: np.matrix, y: list) -> np.float64:
    n_samples = P.shape[1]
    sum_loss = 0

    # This could probably be done without a for-loop!
    for sample in range(n_samples):
        sum_loss+= -np.log(P[y[sample], sample])  # P["the correct label prob", "which sample"]

    return sum_loss / n_samples
    

def computeAccuracy(P: np.matrix, y:list) -> np.float32:
    n_samples = P.shape[1]
    n_correct = 0

    # This could probably be done without a for-loop!
    for sample in range(n_samples):
        pred_label = np.argmax(P[:, sample])

        if pred_label == y[sample]:
            n_correct += 1
    
    return n_correct/n_samples


def evalGradsDiff(grad1, grad2) -> float:
    return np.abs(grad1-grad2) / np.maximum(1e-8, np.abs(grad1) + np.abs(grad2))


def debugGradTest(train_X, train_Y, train_y):
        d_small = 5
        n_small = 3
        m = 6
        lam = 0


        rng = np.random.default_rng()
        small_net = initConvNetParams(hiddenDim=m, inputDim=d_small, labelDim=10, nLayers=2, rng=rng)



        X_small = train_X[0:d_small, 0:n_small]
        Y_small = train_Y[:, 0:n_small]



        P, fpData = applyNetwork(X_small, small_net)

        my_grads = backwardPass(X_small, Y_small, P, small_net, fpData, lam)

        torch_grads = ComputeGradsWithTorch(X_small, train_y[0:n_small], small_net)#, lam)

        for key in my_grads:
            for i in range(len(my_grads[key])):
                diff = evalGradsDiff(my_grads[key][i], torch_grads[key][i])
                print(f"{key}[{i}] max relative error: {np.max(diff)}")
        print("My W grad:\n", my_grads['W'])
        print("Torch W grad:\n", torch_grads['W'])
        print("My b grad:\n", my_grads['b'])
        print("Torch b grad:\n", torch_grads['b'])

        print(diff)



def testGrads():
    train_X, train_Y, train_y = loadBatch(batch="data_batch_1", filename="train")
    val_X, val_Y, val_y = loadBatch(batch="data_batch_2", filename="val")


    test_X, test_Y, test_y = loadBatch(batch="test_batch", filename="test")
    print("train_Y shape:", train_Y.shape)
    train_X, mean_X, std_X = normalize(train_X)
    val_X = applyNormalization(val_X, mean_X, std_X)
    test_X = applyNormalization(test_X, mean_X, std_X) 

    debugGradTest(train_X, train_Y, train_y)



def miniBatchGD(MX: np.array, Y: np.array, y:list, MX_val: np.array, Y_val:np.array, y_val:list, GDParams, init_net: dict, lam: float, rng, f:int, X_train_ims=None) -> dict:
    trained_net = copy.deepcopy(init_net)
    update_steps = [0]
    n_batch = GDParams["n_batch"] # Size of sample to observe before updating weights
    n_epochs = GDParams["n_epochs"] # N loops through the whole dataset
    eta = GDParams["eta"] # learning rate
    n = MX.shape[2]
    y = np.array(y) 



    label_smooth = GDParams.get("label_smoothing", 0.0)
    eta_max_decay = GDParams.get("eta_max_decay", 1.0)

    t = 0 # Counts how many times the weights have been updated! Part of cyclic.

    train_costs = []
    train_losses = []
    train_accs = []
    val_costs = []
    val_losses = []
    val_accs = []

    # initial cost
    P_train, _ = forwardPassConv(MX, trained_net)
    train_loss = computeLoss(P_train, y)
    train_cost = train_loss + lam * sum(np.sum(w**2) for w in trained_net["W"])
    train_accs.append(computeAccuracy(P_train, y))
    train_costs.append(train_cost)
    train_losses.append(train_loss)

    P_val, _ = forwardPassConv(MX_val, trained_net)
    val_loss = computeLoss(P_val, y_val)
    val_cost = val_loss + lam * sum(np.sum(w**2) for w in trained_net["W"])
    val_costs.append(val_cost)
    val_losses.append(val_loss)
    val_accs.append(computeAccuracy(P_val, y_val))

    for e in range(n_epochs):
        #print(f"Epoch: {e+1}/{n_epochs}")
        perm = rng.permutation(n)
        Y = Y[:, perm]
        y = y[perm]
        if DATA_AUG:
            X_train_ims = X_train_ims[:, :, :, perm]
        
        MX = MX[:, :, perm]
        

        for j in range(n//n_batch): # Integer div here!
            j_start = j*n_batch
            j_end = (j+1)*n_batch
            
   
            

            if DATA_AUG:
                img_batch = X_train_ims[:, :, :, j_start:j_end].copy()
                n_b = img_batch.shape[3]
                flip_mask = rng.random(n_b) < 0.5
                img_batch[:, :, :, flip_mask] = img_batch[:, ::-1, :, flip_mask]
                MX_batch = buildMX(img_batch, f)
            else:
                MX_batch = MX[:, :, j_start:j_end]

    
            if t == 0 and DATA_AUG:
                print(f"  flipped {flip_mask.sum()}/{n_b} images")
                print(f"  img_batch shape: {img_batch.shape}, dtype: {img_batch.dtype}")
                # Verify: flipped image's first column should equal original's last column
                img_orig = X_train_ims[:, :, :, 0]
                img_flip = img_orig[:, ::-1, :]
                assert np.allclose(img_flip[:, 0, :], img_orig[:, -1, :])
                print("  flip sanity check passed")


            Y_batch = Y[:, j_start:j_end]
            P, fpData = forwardPassConv(MX_batch, trained_net)
            grads = backwardPassConv(MX_batch, Y_batch, P, trained_net, fpData, lam, label_smooth)
            if t == 0:
                print(f"  grad Fs_flat: mean_abs={np.abs(grads['Fs_flat']).mean():.6f} max={np.abs(grads['Fs_flat']).max():.6f}")
                print(f"  grad W[0]:    mean_abs={np.abs(grads['W'][0]).mean():.6f} max={np.abs(grads['W'][0]).max():.6f}")
                print(f"  grad W[1]:    mean_abs={np.abs(grads['W'][1]).mean():.6f} max={np.abs(grads['W'][1]).max():.6f}")

            if CYCLIC_LR:
                eta = getCurrentCyclicLr(lr_min=GDParams["eta_min"], lr_max=GDParams["eta_max"], n_s=GDParams["n_s"], t=t, double_step=GDParams["double_cyclic"], eta_max_decay=eta_max_decay) 


            for i in range((len(trained_net["W"]))):
                trained_net["W"][i] -= eta * grads["W"][i] # / np.abs(n_batch))
                trained_net["b"][i] -= eta * grads["b"][i] #/ np.abs(n_batch))
            trained_net["Fs_flat"] -= eta * grads["Fs_flat"]
            t += 1

                # Record metrics every 100 update steps
            if t % max(1, GDParams["n_s"] // 2) == 0:
                P_train, _ = forwardPassConv(MX, trained_net)
                train_loss = computeLoss(P_train, y)
                train_cost = train_loss + lam * sum(np.sum(w**2) for w in trained_net["W"])
                train_costs.append(train_cost)
                train_losses.append(train_loss)
                train_accs.append(computeAccuracy(P_train, y))
                

                P_val, _ = forwardPassConv(MX_val, trained_net)
                val_loss = computeLoss(P_val, y_val)
                val_cost = val_loss + lam * sum(np.sum(w**2) for w in trained_net["W"])
                val_costs.append(val_cost)
                val_losses.append(val_loss)
                val_accs.append(computeAccuracy(P_val, y_val))
                update_steps.append(t)


        print(f"Epoch {e+1}/{n_epochs} - Train: {train_cost:.4f}, Val: {val_cost:.4f}")
    
    return trained_net, train_costs, train_losses, val_costs, val_losses, update_steps, train_accs, val_accs


def simplePatchify(X_ims, F, n=5, f=4, nf=2):
    res = np.zeros(shape=(32//f, 32//f, nf, n))
    for img in range(n):
        curr_X = X_ims[: , : , :, img]

        for img_sub_row in range(32//f): # rows
            row_start = img_sub_row * f
            for img_sub_col in range(32//f): # cols
                col_start = img_sub_col * f
   
                for k in range(nf): # for every filter

                
                    F_nf = F[:,:,:,k]
                    X_sub = curr_X[row_start:row_start+f, col_start:col_start+f, :]
                    res[img_sub_row, img_sub_col, k, img]  = np.sum(np.multiply(X_sub, F_nf)) 


    return res



def efficientPatchifyLoop(X_ims, F, n=5, f=4, nf=2):

    n_p = (32//f)**2

    MX = np.zeros(shape=(n_p, f*f*3, n))
    conv_outputs_mat = np.zeros(shape=(n_p, nf, n))
    Fs_flat = F.reshape((f*f*3, nf), order="C")

    for img in range(n):
        curr_X = X_ims[: , : , :, img]
        for img_sub_row in range(32//f): # rows
            row_start = img_sub_row * f
            for img_sub_col in range(32//f): # cols
                col_start = img_sub_col * f
                X_patch = curr_X[row_start:row_start+f, col_start:col_start+f, :]

                l = img_sub_row * (32//f) + img_sub_col # As MX will have 64 rows, this converts row + cols to a row-based index

                MX[l,:, img] = X_patch.reshape((1, f*f*3), order="C")


        conv_outputs_mat[:,:,img] = np.matmul(MX[:,:,img], Fs_flat)
    
    return conv_outputs_mat



def efficientPatchify(X_ims, F, n=5, f=4, nf=2):

    n_p = (32//f)**2

    MX = np.zeros(shape=(n_p, f*f*3, n))
    conv_outputs_mat = np.zeros(shape=(n_p, nf, n))
    Fs_flat = F.reshape((f*f*3, nf), order="C")

    for img in range(n):
        curr_X = X_ims[: , : , :, img]
        for img_sub_row in range(32//f): # rows
            row_start = img_sub_row * f
            for img_sub_col in range(32//f): # cols
                col_start = img_sub_col * f
                X_patch = curr_X[row_start:row_start+f, col_start:col_start+f, :]

                l = img_sub_row * (32//f) + img_sub_col # As MX will have 64 rows, this converts row + cols to a row-based index

                MX[l,:, img] = X_patch.reshape((1, f*f*3), order="C")


        

    conv_outputs_mat = np.einsum('ijn, jl ->iln', MX, Fs_flat, optimize=True)
    
    return conv_outputs_mat

def buildMX(X_ims, f):
    n = X_ims.shape[3]
    n_p = (32 // f) ** 2
    MX = np.zeros(shape=(n_p, f*f*3, n), dtype=np.float64)

    for img in range(n):
        curr_X = X_ims[:, :, :, img]
        for img_sub_row in range(32 // f):
            row_start = img_sub_row * f
            for img_sub_col in range(32 // f):
                col_start = img_sub_col * f
                X_patch = curr_X[row_start:row_start+f, col_start:col_start+f, :]
                l = img_sub_row * (32 // f) + img_sub_col
                MX[l, :, img] = X_patch.reshape(f*f*3, order='C')

    return MX


def initConvNetParams(f, nf, nh, K, rng):
    n_p = (32//f)**2

    init_net = {}
    init_net["W"] = [None] * 2
    init_net["b"] = [None] * 2

    init_net["W"][0] = (np.sqrt(2/(nf*n_p))) * rng.standard_normal(size = (nh, n_p*nf))
    init_net["b"][0] = np.zeros((nh, 1))

    init_net["W"][1] = (np.sqrt(2/nh)) * rng.standard_normal(size = (K, nh))
    init_net["b"][1] = np.zeros((K, 1))

    init_net["Fs_flat"] = np.sqrt(2/(3*f*f)) * rng.standard_normal(size=(3*f*f, nf))

    return init_net


def forwardPassConv(MX, params):
    fpData = {}
    W = params["W"]
    b = params["b"]
    Fs_flat = params["Fs_flat"]



    conv_outputs = applyConv(MX, Fs_flat)                                        # (n_p, nf, n)
    n = MX.shape[2]
    n_p, nf = conv_outputs.shape[0], conv_outputs.shape[1]
    conv_flat = np.fmax(conv_outputs.reshape((n_p*nf, n), order='C'), 0) 
   

    # Technically its the second layer as we pre-computed the patchify layer above!

    hidden_1 = (W[0] @ conv_flat) + b[0] # @: Matrix mult in numpy. *: element wise multiplication
    fpData["s1"] = hidden_1

    hidden_1 = np.maximum(0, hidden_1)

    score = (W[1] @ hidden_1) + b[1]


    fpData["h"] = hidden_1
    fpData["conv_flat"] = conv_flat
    
    fpData["p"] = softmax(score)

    return fpData["p"], fpData


def backwardPassConv(MX: np.array, Y: np.array, P: np.array, network:dict, fpData: dict, lam:float, label_smooth:float|None = 0) -> dict:
    grads = {}
    grads["W"] = [None] * 2
    grads["b"] = [None] * 2

    W = network["W"]
    h = fpData["h"]
    p = fpData["p"]
    s1 = fpData["s1"]
    conv_flat = fpData["conv_flat"]
    Fs_flat = network["Fs_flat"]

    n_p = MX.shape[0]
    nf = Fs_flat.shape[1]
    n = MX.shape[2]

    Y_smooth = labelSmoothing(Y, label_smooth)

    # outpur layer
    G_batch = -(Y_smooth - P)
    grads["W"][1] = ((G_batch @ h.transpose()) / n) + (2*lam*W[1])
    grads["b"][1] = (G_batch @ np.ones((n, 1)))/ n

    # hidden layer:
    G_batch = W[1].transpose() @ G_batch
    G_batch = G_batch * (s1 > 0)
    grads["W"][0] = ((G_batch @ conv_flat.T) / n) + (2*lam*W[0])
    grads["b"][0] = (G_batch @ np.ones((n, 1))) / n


    G_batch = W[0].T @ G_batch                                  
    G_batch = G_batch * (conv_flat > 0)                         
    GG = G_batch.reshape((n_p, nf, n), order='C')               

    MXt = np.transpose(MX, (1, 0, 2))
    grads["Fs_flat"] = np.einsum('ijn, jln -> il', MXt, GG, optimize=True) / n + 2*lam*Fs_flat

    return grads


def applyConv(MX, Fs_flat):
    return np.einsum('ijn,jl->iln', MX, Fs_flat, optimize=True)


def createMX(X, f):
    X_ims = np.transpose(X.reshape((32, 32, 3, X.shape[1]), order='F'), (1, 0, 2, 3))
    return buildMX(X_ims.astype(np.float64), f)

def convertToImg(X):
    return np.transpose(X.reshape((32, 32, 3, X.shape[1]), order='F'), (1, 0, 2, 3))



def getCurrentCyclicLr(lr_min, lr_max, n_s, t, double_step=False, eta_max_decay=1):
    
    if not double_step:

        cycle = t // (2 * n_s)
        lr_max_curr = lr_max * (eta_max_decay ** cycle)
        l = cycle # Which cycle we are at currently!
        if t >= 2*l*n_s and t <= (2*l + 1) * n_s:
            return lr_min + ((t - 2*l*n_s) / n_s) * (lr_max_curr - lr_min) # Eq: 14
        
        return lr_max_curr - ((t - (2*l + 1)*n_s) / n_s) * (lr_max_curr - lr_min) # Eq: 15
    else:

        cycle_start = 0
        cycle = 0

        while t>= cycle_start + 2*n_s:
            cycle_start += 2 * n_s
            n_s *= 2
            cycle += 1

        lr_max_curr = lr_max * (eta_max_decay ** cycle)
        t -= cycle_start
    
        if t < n_s:
            return lr_min + (t / n_s) * (lr_max_curr - lr_min)
        
        return lr_max_curr - ((t - n_s) / n_s) * (lr_max_curr - lr_min)
    

def labelSmoothing(Y, epsilon=0.1):
    K = Y.shape[0]
    return Y * (1 - epsilon) + (1 - Y) * (epsilon / (K - 1)) if epsilon > 0 else Y


    


def main():

    train_X_1, train_Y_1, train_y_1 = loadBatch(batch="data_batch_1", filename="batch_1")
    train_X_2, train_Y_2, train_y_2 = loadBatch(batch="data_batch_2", filename="batch_2")
    train_X_3, train_Y_3, train_y_3 = loadBatch(batch="data_batch_3", filename="batch_3")
    train_X_4, train_Y_4, train_y_4 = loadBatch(batch="data_batch_4", filename="batch_4")
    X_5, Y_5, y_5 = loadBatch(batch="data_batch_5", filename="batch_5")

    train_X = np.concatenate([train_X_1, train_X_2, train_X_3, train_X_4, X_5[:, 0:9000]], axis=1)
    train_Y = np.concatenate([train_Y_1, train_Y_2, train_Y_3, train_Y_4, Y_5[:, 0:9000]], axis=1)
    train_y = train_y_1 + train_y_2 + train_y_3 + train_y_4 + y_5[0:9000]


    val_X = X_5[:,9000:]
    val_Y = Y_5[:,9000:]
    val_y = y_5[9000:]

    test_X, test_Y, test_y = loadBatch(batch="test_batch", filename="test")
    print("train_Y shape:", train_Y.shape)

    train_X, mean_X, std_X = normalize(train_X)
    val_X = applyNormalization(val_X, mean_X, std_X)
    test_X = applyNormalization(test_X, mean_X, std_X)  

    if DATA_AUG:
        X_train_ims = convertToImg(train_X).astype(np.float64) 
    else:
        X_train_ims = None


    f  = 4
    nf = 80
    nh = 500
    double_cyclic = True

    MX_train = createMX(train_X, f)
    MX_val = createMX(val_X, f)
    MX_test = createMX(test_X, f)
    

    lam = 0.0025 #0.0025 #0.0023
    epsilon = 0.1


    rng = np.random.default_rng()
    seed = 42
    BitGen = type(rng.bit_generator)
    rng.bit_generator.state = BitGen(seed).state


    init_net_params = initConvNetParams(f=f, nf=nf, nh=nh, K=10, rng=rng)


    n_batch = 100
    n_s = 800 #2 * int(np.floor(train_X.shape[1] / 100)) #800
    n_cycles = 4
    n_updates_per_epoch = MX_train.shape[2] // n_batch
    eta_max_decay = 1.0 # SET THIS TO 1.0 FOR THE NON-BONUS ASSIGNMENTS


    if double_cyclic:
        total_steps = n_s * 2 * (2**n_cycles - 1)
    else:
        total_steps = n_s * 2 * n_cycles

    n_epochs = int(np.ceil(total_steps / n_updates_per_epoch))

    print(n_epochs)
 
    GDParams = {"n_batch": n_batch, "eta": 0.01, "n_epochs": n_epochs, "eta_min": 1e-5, "eta_max": 1e-1, "n_s": n_s, "double_cyclic": double_cyclic, "label_smoothing": epsilon, "eta_max_decay": eta_max_decay}
    
    t0 = time.time()
    trained_net, train_costs, train_losses, val_costs, val_losses, update_steps, train_accs, val_accs = miniBatchGD(MX_train, train_Y, train_y, MX_val, val_Y, val_y, GDParams, init_net_params, lam, rng,X_train_ims=X_train_ims ,f=f)
    train_time = time.time() - t0
    print(f"Training time: {train_time:.1f}s")

    P_test, _ = forwardPassConv(MX_test, trained_net)
    test_acc = computeAccuracy(P_test, test_y)
    print(f"Test accuracy: {test_acc * 100:.2f}%")

    plotCosts(train_costs, val_costs, train_losses, val_losses, train_accs, val_accs, x_axis=update_steps, title=f"Architecture 5 eta_max_decay (f={f}, nf={nf}, nh={nh}, eta_max_decay={eta_max_decay}, lam={lam}) – Test acc {test_acc*100:.2f}%")
   

def testGD():
  
    rng = np.random.default_rng(42)
    train_X, _, train_y = loadBatch(batch="data_batch_1")
    train_X = train_X[:, :200]
    train_y = train_y[:200]
    train_Y = np.zeros((10, 200))
    for i, lbl in enumerate(train_y): 
        train_Y[lbl, i] = 1

    train_X, mean, std = normalize(train_X)
    X_ims = np.transpose(train_X.reshape((32,32,3,200), order='F'), (1,0,2,3))
    MX = buildMX(X_ims, f=4)


    init = initConvNetParams(f=4, nf=10, nh=50, K=10, rng=rng)
    P0, _ = forwardPassConv(MX, init)
    print(f"Initial loss: {computeLoss(P0, train_y):.4f}, initial acc: {computeAccuracy(P0, train_y):.4f}")




    GDParams = {"n_batch":100, "n_epochs":20, "eta":0.05, "eta_min":0.05, "eta_max":0.05, "n_s":800}
    trained, *_ = miniBatchGD(MX, train_Y, train_y, MX, train_Y, train_y, GDParams, init, lam=0.001, rng=rng)

    print(f"Final Fs_flat[0,0]:   {trained['Fs_flat'][0, 0]:.6f}")
    P, _ = forwardPassConv(MX, trained)
    print(f"Final loss: {computeLoss(P, train_y):.4f}, final acc: {computeAccuracy(P, train_y):.4f}")


def testEfficientVer():
    debug_file = "debug_info.npz"
    load_data = np.load(debug_file)
    X = load_data["X"]
    Fs = load_data["Fs"]
    n = 5

    X_ims = np.transpose(X.reshape((32, 32, 3, n), order='F'), (1, 0, 2, 3))
    print("X_ims shape:", X_ims.shape)
    print("F shape:", Fs.shape)
    simple = simplePatchify(X_ims, Fs)
    print("simple shape:", simple.shape)

    res = np.allclose(simple, load_data['conv_outputs'])
    print("----------------------------------------------")
    print("Slow Implement Match 'conv_outputs'?", res)
    print("----------------------------------------------")
    #print(simple)
    #print("----------------------------------------------")
    #print(load_data['conv_outputs'])

    simple_flat = simple.reshape(((32//4)**2, 2, n), order="C")

    fast = efficientPatchify(X_ims, Fs)
    res_fast = np.allclose(simple_flat, fast)
    res_fast_conv = np.allclose(fast, load_data['conv_outputs'].reshape(((32//4)**2, 2, n), order="C"))
    
    print("Fast Implement Match Simple?", res_fast)
    print("----------------------------------------------")
    print("Fast Implement Match 'conv_outputs'?", res_fast_conv)
    print("----------------------------------------------")
    return


def testForwardConvPass():
    load = np.load("debug_info.npz")
    n = 5
    X = load['X']
    X_ims = np.transpose(X.reshape((32, 32, 3, n), order='F'), (1, 0, 2, 3))
    MX = buildMX(X_ims, f=4)   # factor this out of efficientPatchify

    Fs_flat = load['Fs'].reshape((4*4*3, 2), order='C')
    params = {"W":  [load['W1'], load['W2']], "b":  [load['b1'], load['b2']], "Fs_flat": Fs_flat}

    P, fp = forwardPassConv(MX, params)

    print("----------------------------------------------")
    print("conv_flat match:", np.allclose(fp["conv_flat"], load['conv_flat']))
    print("----------------------------------------------")
    print("X1 match:", np.allclose(fp["h"], load['X1']))
    print("----------------------------------------------")
    print("P match:", np.allclose(fp["p"], load['P']))
    print("----------------------------------------------")
    return
    

def testBackwardConvPass():
    load = np.load("debug_info.npz")
    n = 5
    X = load['X']
    X_ims = np.transpose(X.reshape((32, 32, 3, n), order='F'), (1, 0, 2, 3))
    MX = buildMX(X_ims, f=4)   # factor this out of efficientPatchify

    Fs_flat = load['Fs'].reshape((4*4*3, 2), order='C')
    params = {"W":  [load['W1'], load['W2']], "b":  [load['b1'], load['b2']], "Fs_flat": Fs_flat}

    P, fp = forwardPassConv(MX, params)


    print("----------------------------------------------")
    print("conv_flat match:", np.allclose(fp["conv_flat"], load['conv_flat']))
    print("----------------------------------------------")
    print("X1 match:", np.allclose(fp["h"], load['X1']))
    print("----------------------------------------------")
    print("P match:", np.allclose(fp["p"], load['P']))
    print("----------------------------------------------")

    grads = backwardPassConv(MX, load['Y'], P, params, fp, lam=0, label_smooth=0)

    print("grad_Fs_flat match:", np.allclose(grads["Fs_flat"], load['grad_Fs_flat']))
    print("----------------------------------------------")

    return


def testDoubleCyclic():
    for t in [0, 400, 800, 1200, 1600, 2400, 3200, 4000, 4800, 6400, 8000, 9600, 11199]:
        lr = getCurrentCyclicLr(1e-5, 1e-1, 800, t, double_step=True)
        print(f"t={t:5d}  lr={lr:.5f}")


def testLabelSmoothing():
    load = np.load("debug_info.npz")
    Y = load["Y"]
    Y_sm = labelSmoothing(Y, 0.1)
    print(Y_sm.sum(axis=0)) 

def testEtaMaxDecay():
    for t in [0, 800, 1600, 3200, 4800, 8000, 11199, 16000, 24000]:
        lr = getCurrentCyclicLr(1e-5, 1e-1, 800, t, double_step=True, eta_max_decay=0.7)
        print(f"t={t:5d}  lr={lr:.5f}")



if __name__ == "__main__":
    CYCLIC_LR = True
    DATA_AUG = True
    main()
import numpy as np
import pandas as pd
from pathlib import Path
from wpt_model import ss_metrics
from processor_model import vectorized, VDD_FLOOR
from config import *

class IntegratedProblem:
    def __init__(self,demand,candidates,dist):
        self.demand=demand; self.candidates=candidates; self.D=np.asarray(dist,float)
        self.positive=self.demand['population_clean'].to_numpy(float)>0
        self.n_cont=8 # f,L1,L2,gap,dx,dy,theta,VDD
        self.n_int=2   # CPU frequency option index, core count
        self.n_bin=N_CANDIDATES
        self.n_var=self.n_cont+self.n_int+self.n_bin
        self.xl=np.concatenate([[WPT_FREQ_MIN_KHZ,L1_MIN_UH,L2_MIN_UH,AIR_GAP_MIN_MM,MISALIGN_X_MIN_MM,MISALIGN_Y_MIN_MM,ANGLE_MIN_DEG,VDD_MIN],[0,1],np.zeros(self.n_bin)])
        self.xu=np.concatenate([[WPT_FREQ_MAX_KHZ,L1_MAX_UH,L2_MAX_UH,AIR_GAP_MAX_MM,MISALIGN_X_MAX_MM,MISALIGN_Y_MAX_MM,ANGLE_MAX_DEG,VDD_MAX],[len(CPU_FREQ_OPTIONS_MHZ)-1,2],np.ones(self.n_bin)])
        self.cover_masks=self._cover_masks()
        self.required_mask=sum((1<<int(i)) for i in np.where(self.positive)[0])
        self.total_peak=float(self.demand['peak_charging_demand_vehicles'].sum())

    def _cover_masks(self):
        masks=[]
        for j in range(self.n_bin):
            mask=0
            covered=np.where(self.D[:,j]<=MAX_SERVICE_DISTANCE_KM)[0]
            for i in covered: mask |= 1<<int(i)
            masks.append(mask)
        return masks

    def greedy_seed(self):
        selected=[]; mask=0
        uncovered=self.required_mask
        while uncovered and len(selected)<self.n_bin:
            best=-1; bestgain=-1
            for j,m in enumerate(self.cover_masks):
                if j in selected: continue
                gain=(m & uncovered).bit_count()
                if gain>bestgain: bestgain=gain; best=j
            if best<0: break
            selected.append(best); mask |= self.cover_masks[best]; uncovered=self.required_mask & ~mask
        bits=np.zeros(self.n_bin,float)
        bits[selected]=1
        return bits

    def repair(self,X):
        X=X.copy();
        X[:,self.n_cont]=np.clip(np.rint(X[:,self.n_cont]),0,len(CPU_FREQ_OPTIONS_MHZ)-1)
        X[:,self.n_cont+1]=np.clip(np.rint(X[:,self.n_cont+1]),1,2)
        b=X[:,self.n_cont+self.n_int:]
        b[:]= (b>=0.5).astype(float)
        for i in range(len(X)):
            if b[i].sum()<1: b[i, int((i*2654435761) % self.n_bin)]=1
        return X

    def evaluate(self,X):
        f=X[:,0]*1e3; L1=X[:,1]*1e-6; L2=X[:,2]*1e-6
        gap=X[:,3]*1e-3; dx=X[:,4]*1e-3; dy=X[:,5]*1e-3; th=X[:,6]; vdd=X[:,7]
        # Capacitors are analytically selected to enforce exact series resonance.
        C1=1/((2*np.pi*f)**2*L1); C2=1/((2*np.pi*f)**2*L2)
        freq_idx=np.rint(X[:,8]).astype(int); cores=np.rint(X[:,9]).astype(int)
        w=ss_metrics(f,L1,L2,C1,C2,gap,dx,dy,th)
        active=(X[:,self.n_cont+self.n_int:]>=0.5).astype(np.uint8)
        n_active_vec=active.sum(axis=1)
        mean_node_load=self.total_peak/np.maximum(n_active_vec,1)
        wpt_complexity=(1.0 + 0.30*np.abs(f/1e3-85.0)/5.0 + 0.55*np.clip(w['k']/0.30,0.0,2.0) + 0.20*np.sqrt(dx*dx+dy*dy)/0.10 + 0.10*np.abs(th)/10.0)
        load_factor=1.0 + 0.75*(mean_node_load/NODE_CAPACITY_VEHICLES)
        workload_factor=wpt_complexity*load_factor
        lat,pwr,e_ctrl,freq,vmin=vectorized(vdd,freq_idx,cores,workload_factor)
        F=np.zeros((len(X),4),float); CV=np.zeros(len(X),float)
        for r in range(len(X)):
            active_idx=np.flatnonzero(active[r]); n_active=int(n_active_vec[r])
            mask=0
            for j in active_idx: mask |= self.cover_masks[int(j)]
            missing=(self.required_mask & ~mask).bit_count()
            capacity_short=max(0.0,self.total_peak - n_active*NODE_CAPACITY_VEHICLES)/max(self.total_peak,1.0)
            latency_v=max(0.0,lat[r]*1000-LATENCY_LIMIT_MS)/LATENCY_LIMIT_MS
            aligned_v=max(0.0,ALIGNED_EFFICIENCY_MIN-w['eta_aligned'][r])/ALIGNED_EFFICIENCY_MIN
            power_v=max(0.0,OUTPUT_POWER_MIN_W-w['Pload_W'][r])/OUTPUT_POWER_MIN_W
            vmin_v=max(0.0,vmin[r]-vdd[r])/(VDD_MAX-VDD_MIN)
            service_v=missing/max(1,self.positive.sum())
            CV[r]=service_v+capacity_short+latency_v+aligned_v+power_v+vmin_v
            daily_cpu_wh=n_active*e_ctrl[r]*(86400/CONTROL_PERIOD_S)/3600
            F[r]=[1-w['eta_wpt'][r],daily_cpu_wh,lat[r],float(n_active)]
        return F,CV

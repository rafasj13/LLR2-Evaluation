from .synthetic_networks import SyntheticData
import random
import numpy as np
import pandas as pd

class SPBNDrifts:
    def __init__(self, key):
        self.synthetic = SyntheticData(key)

        self.nodes = [node[0] for node in self.synthetic.node_types()]
        self.arcs = self.synthetic.arcs()
        self.node_types = self.synthetic.node_types()

    
    def sudden_drift(self, node_percent, size, drift_indexes, seed):
        np.random.seed(seed)
        
        stream = []
        size_k = drift_indexes[0]
        data = self.synthetic.dataframe(size_k, seed)
        stream = [data]
        index_and_nodes_drift = {k:[] for k in drift_indexes}
        for k in range(len(drift_indexes)):

            n_modify =  int(len(self.nodes)*node_percent)
            nodes_to_change = random.sample(self.nodes, n_modify)
            index_and_nodes_drift[drift_indexes[k]] = nodes_to_change
            
            if k<len(drift_indexes)-1:
                size_k = drift_indexes[k+1]-drift_indexes[k]
            else:
                size_k = size - drift_indexes[k]

    
            data = self.synthetic.dataframe(size_k, seed)
            for node in nodes_to_change:
                random_mean = random.randint(3, 20)
                data[node] = data[node].apply(lambda x: x + np.random.normal(random_mean, 1))
            stream.append(data)
        stream = pd.concat(stream).reset_index(drop=True)
        return stream, index_and_nodes_drift


    
    def incremental_drift(self, node_percent, size, drift_indexes, seed):
        np.random.seed(seed)
        
        stream = []
        size_k = drift_indexes[0]
        data = self.synthetic.dataframe(size_k, seed)
        stream = [data]
        mean_node_drifted = {}
        n_modify =  int(len(self.nodes)*node_percent)
        nodes_to_change = random.sample(self.nodes, n_modify)
        for node in nodes_to_change:
            mean_node_drifted[node] = 0

        index_and_nodes_drift = {k:nodes_to_change for k in drift_indexes}
        for k in range(len(drift_indexes)):
            if k<len(drift_indexes)-1:
                size_k = drift_indexes[k+1]-drift_indexes[k]
            else:
                size_k = size - drift_indexes[k]

            data = self.synthetic.dataframe(size_k, seed)
            finish = int(size_k*1/2)
            for node in nodes_to_change:
                prev_mean = mean_node_drifted[node]
                new_mean = random.randint(3, 20)
                mean_node_drifted[node] += new_mean

                for i in range(size_k):
                    if i<=finish: 
                        data.loc[data.index[i], node] += np.random.normal(prev_mean + new_mean*(i/finish), 1)
                    elif i>finish:
                        data.loc[data.index[i], node] += np.random.normal(mean_node_drifted[node], 1)

            stream.append(data)
        stream = pd.concat(stream).reset_index(drop=True)
        return stream, index_and_nodes_drift
    
    def gradual_drift(self, node_percent, size, drift_indexes, seed):
        np.random.seed(seed)
        
        stream = []
        size_k = drift_indexes[0]
        data = self.synthetic.dataframe(size_k, seed)
        stream = [data]
        mean_node_drifted = {}
        n_modify =  int(len(self.nodes)*node_percent)
        nodes_to_change = random.sample(self.nodes, n_modify)
        for node in nodes_to_change:
            mean_node_drifted[node] = 0
        
        index_and_nodes_drift = {k:nodes_to_change for k in drift_indexes}
        for k in range(len(drift_indexes)):
            if k<len(drift_indexes)-1:
                size_k = drift_indexes[k+1]-drift_indexes[k]
            else:
                size_k = size - drift_indexes[k]

            data = self.synthetic.dataframe(size_k, seed)
            finish = int(size_k*1/2)
            for node in nodes_to_change:
                prev_mean = mean_node_drifted[node]
                new_mean = random.randint(3, 20)
                mean_node_drifted[node] += new_mean

         
                probabilities = np.linspace(0, 1, finish)
                rand_thresholds = np.random.rand(finish)
                use_gradual = rand_thresholds < probabilities
                for i in range(size_k):
                    if i<finish: 
                        if use_gradual[i]:
                            data.loc[data.index[i], node] += np.random.normal(prev_mean+new_mean, 1)
                        else:
                            data.loc[data.index[i], node] += np.random.normal(prev_mean, 1)
                    else:
                        data.loc[data.index[i], node] += np.random.normal(mean_node_drifted[node], 1)

            stream.append(data)
        stream = pd.concat(stream).reset_index(drop=True)
        return stream, index_and_nodes_drift
    
    def incremental_reocurring_drift(self, node_percent, size, drift_indexes, seed):
        np.random.seed(seed)
        
        stream = []
        size_k = drift_indexes[0]
        data = self.synthetic.dataframe(size_k, seed)
        stream = [data]
        index_and_nodes_drift = {k:[] for k in drift_indexes}
        for k in range(len(drift_indexes)):

            n_modify =  int(len(self.nodes)*node_percent)
            nodes_to_change = random.sample(self.nodes, n_modify)
            index_and_nodes_drift[drift_indexes[k]] = nodes_to_change

            if k<len(drift_indexes)-1:
                size_k = drift_indexes[k+1]-drift_indexes[k]
            else:
                size_k = size - drift_indexes[k]

            data = self.synthetic.dataframe(size_k, seed)
            first_phase = int(size_k*1/3)
            second_phase = size_k - first_phase
            for node in nodes_to_change:
                random_mean = random.randint(3, 20)

                for i in range(size_k):
                    if i<=first_phase:
                        data.loc[data.index[i], node] = data.loc[data.index[i], node] + np.random.normal(random_mean*(i/first_phase), 1)
                    elif i>first_phase and i<second_phase:
                        data.loc[data.index[i], node] = data.loc[data.index[i], node] + np.random.normal(random_mean, 1)
                    elif i>=second_phase:
                        data.loc[data.index[i], node] = data.loc[data.index[i], node] + np.random.normal(random_mean, 1) - np.random.normal(random_mean*((i-second_phase)/first_phase), 1)

            stream.append(data)
        stream = pd.concat(stream).reset_index(drop=True)
        return stream, index_and_nodes_drift

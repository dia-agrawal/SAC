import numpy as np 

class ReplayBuffer():
    def __init__(self, max_size, input_shape, n_actions): 
        self.mem_size = max_size #total capacity of replay buffer
        self.mem_cntr = 0 #how many transistions have we stored so far
        self.state_memory = np.zeros((self.mem_size, *input_shape))
        self.new_state_memory = np.zeros((self.mem_size, *input_shape)) #states that result after our actions
        self.action_memory = np.zeros((self.mem_size, n_actions)) 
        self.reward_memory = np.zeros(self.mem_size) 
        self.terminal_memory = np.zero(self.mem_size, dtype=np.bool) #done flags from env as a way to set terminal states to 0
    
    def store_transitions(self, state, action, reward, state_, done):
        index = self.mem_cntr % self.mem_size 
        
        #then we are going to set the numpy arrays at that index equal 
        #to the parameters that we passed in from our function 
        
        self.state_memory[index] = state
        self.new_state_memory[index] = state_
        self.action_memory[index] = action 
        self.reward_memory[index] = reward
        self.terminal_memory[index] = done 
        
        self.mem_cntr += 1
        
    #function to sample buffer
    def sample_buffer(self, batch_size):
        max_mem = min(self.mem_cntr, self.mem_size)
        #max mem is either transitions early training or buffer capcity 
        
        batch = np.random.choice(max_mem, batch_size) 
        
        states = self.state.state_memory[batch]
        states_ = self.new_state_memory[batch]
        actions = self.action_memory[batch]
        rewards = self.reward_memory[batch]
        dones = self.terminal_memory[batch] #haha
        
        return states, actions, rewards, states_, dones 
    
    
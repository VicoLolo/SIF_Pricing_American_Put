"""This code showcases the class Tian tree. This class will build what a Tian tree is.
This is a binomial tree that provides better convergence properties, as we said in the report"""

import numpy as np

class TianTree:

    def __init__(self, S0, K, r, sigma, T, N): # Every parameters needed
        self.S0 = S0
        self.K = K
        self.r = r
        self.sigma = sigma
        self.T = T
        self.N = N

        self.DT = T/N # this is the time step Delta T
        self.calculate_params()

    def calculate_params(self):
        v = np.exp(self.sigma**2 * self.DT)
        rn = np.exp(self.r * self.DT)
        discr = np.sqrt(v**2 + 2*v -3)

        # For up and down moves (by multiplication)
        self.u = 0.5 * rn * v * (v + 1 + discr)
        self.d = 0.5 * rn * v * (v + 1 - discr)

        # The risk neutral probability is :
        self.p = (rn - self.d)/(self.u - self.d)

        #finally the discount factor
        self.discount_factor = np.exp(-self.r * self.DT)

    def build_prices_tree(self):
        """This methods is computing stock prices at each node of the tree"""
        stock_tree = np.zeros((self.N+1, self.N+1))

        for i in range(self.N+1):
            for j in range(i+1):
                # i is the time step numero i, and j define for example the number of time the stock
                # went down. It is down j times and up (i-j) times
                stock_tree[i,j] = self.S0 * (self.u** (i-j)) * (self.d ** j)
        return stock_tree

    def backward_induction_am_put(self, stock_tree):
        """This methods will perform the backward induction for an American put option"""
        # We first need to compute the tree that mirrors the option value at each node
        option_tree = np.zeros((self.N+1, self.N+1))

        # The terminal condition must be expressed : we look first at the last nodes of the tree
        for j in range(self.N + 1):
            option_tree[self.N,j] = max(self.K - stock_tree[self.N,j], 0)
            # we only need to compute the payoff, because we are at maturity of our option

        #Now there is a backward induction
        for i in range(self.N-1,-1,-1): # self.N - 1 is included in the loop !!!
            for j in range(i+1):
                continuation_value  = self.discount_factor * (self.p * option_tree[i+1,j] + (1-self.p) * option_tree[i+1,j+1])
                # Or we can look at the exercise value
                exercise_value = max(self.K - stock_tree[i,j], 0)
                # And then we must choose between the two :
                option_tree[i,j] = max(continuation_value, exercise_value)

                # This is happening because American put allows to exercise before maturity.
        return option_tree

    def benchmark_european_put(self, stock_tree):
        '''That is the same but we only exercise at maturity'''
        option_tree = np.zeros((self.N + 1, self.N + 1))
        for j in range(self.N + 1):
            option_tree[self.N,j] = max(self.K - stock_tree[self.N,j], 0)
        for i in range(self.N-1,-1,-1):
            for j in range(i+1):
                option_tree[i,j] = self.discount_factor * (self.p * option_tree[i+1,j] + (1-self.p) * option_tree[i+1,j+1])
        return option_tree

    # By doing it step by step, we can now have the price by taking the first node:
    def pricing_american(self):
        stock_tree = self.build_prices_tree()
        option_tree = self.backward_induction_am_put(stock_tree)
        return option_tree[0,0], stock_tree, option_tree

    def pricing_european(self):
        stock_tree = self.build_prices_tree()
        option_tree = self.benchmark_european_put(stock_tree)
        return option_tree[0,0] # only the price is relevant for the analysis
    # If we decide to price both at the same time, we have :

    def price_both(self):
        stock_tree = self.build_prices_tree()
        am_put = self.backward_induction_am_put(stock_tree)
        eur_put = self.benchmark_european_put(stock_tree)

        am_price = am_put[0,0]
        eur_price = eur_put[0,0]

        # For our analysis, it will be important to get the early exercise premium
        # We know that an american option will always be more expensive than a european option
        # because we can exercise before maturity. It gives us more chances to have a positive payoff

        dico = {'american' : am_price,
                'european' : eur_price,
                'early_exercise_premium': am_price - eur_price,
                'premium_per' : ((am_price/eur_price) - 1) * 100 if eur_price > 0 else 0}

        return dico

    def get_tree_params(self):
        # It is suitable to use a dictionary here in order to return every relevant parameters
        return {
            'u': self.u,
            'd': self.d,
            'p': self.p,
            'discount_factor': self.discount_factor,
            'DT': self.DT
        }

# Now we can use our previous methods to have access to the price by using only one method
# (that is calling the other methods in a chain)

def price_am_put_tian(S0, K, r, sigma, T, N):
    tian_tree = TianTree(S0, K, r, sigma, T, N) # we call __init__
    result = tian_tree.price_both()
    return result

if __name__ == "__main__":
    # We can define some parameters for testing the pricing
    S0 = 100
    K = 105 # in-the-money put
    r = 0.05
    sigma = 0.2 # this is a reasonable level of volatility (see VIX)
    T = 1.0 # 1 year
    N = 100

    result =  price_am_put_tian(S0, K, r, sigma, T, N)
    print("The price of this American Put is approximately : $", round(result['american'],4))
    print("\n For the benchmark (european put), the price is $", round(result['european'],4))
    print("\n The early exercise premium is $", round(result['early_exercise_premium'],4))



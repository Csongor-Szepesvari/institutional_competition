import jax.numpy as jnp

class Category():
    def __init__(self, name, mean, std, size):
        self.mean = mean
        self.std = std
        self.size = size
        self.name = name

    def get_samples(self, n:int):
        if n > self.size:
            raise ValueError("Error: we can't sample more than there are elements in this category.")
        else:
            rng = np.random.default_rng()
            return rng.normal(loc=self.mean, scale=self.std, size=n)

    def get_mean(self):
        return self.mean

    def get_std(self):
        return self.std

    def get_size(self):
        return self.size

    def get_name(self):
        return self.name

class CombinedCategory():
    def __init__(self, name, mean1, mean2, std1, std2, size1, size2):
        self.mean1 = mean1
        self.mean2 = mean2
        self.std1 = std1
        self.std2 = std2
        self.size1 = size1
        self.size2 = size2
        self.name = name

    def get_mean(self):
        return (self.mean1 + self.mean2) / 2

    def get_std(self):
        return (self.std1**2 + self.std2**2)**(1/2)/2

    def get_size(self):
        return self.size1 + self.size2

    def get_name(self):
        return self.name


'''
Player class
'''
class Player():
    def __init__(self, win_value:float, blind:bool, level:int, name:str):
        '''
        Initializer for a Player object, takes in the following parameters:
        win_value: the value used to calculate the probability of victory for player collisions
        blind: a boolean value that determines if the player is blind or not
        level: an integer value that determines the level of the player, with 0 not optimizing past the single-player level and 1+ optimizing for multiple iterations
        ''' 
        self.strategy = {"Q1":0, "Q2":0, "Q3":0, "Q4":0}
        self.blind_strategy = {"high":0, "low":0}
        self.win_value = win_value
        self.blind = blind
        self.level = level
        self.name = name

    def update_blind_strategy(self, strategy, game):
        '''
        To update the blind strategy with these categories we have to multiply the probabilities with the category sizes to get the total occupancy and convert it into low and high
        '''
        #print(game.categories)
        #print(strategy)
        q3 = game.categories["Q3"] # was put in for testing purposes
        self.blind_strategy["high"] = strategy["Q1"] * game.categories["Q1"].get_size() + strategy["Q2"] * game.categories["Q2"].get_size() / (game.categories["Q1"].get_size() + game.categories["Q2"].get_size())
        self.blind_strategy["low"] = strategy["Q3"] * q3.get_size() + strategy["Q4"] * game.categories["Q4"].get_size() / (q3.get_size() + game.categories["Q4"].get_size())


    def update_strategy(self, blind_strategy, game):
        '''This method updates the player strategy based on the blind strategy given'''

        # we need to ensure that the strategies we're transferring are translating to integers

        # we need to find the fixed number then distribute relative to their ratios
        '''
        to_admit_high = blind_strategy['high']*(game.categories["Q1"].get_size() + game.categories["Q2"].get_size())
        assert to_admit_high.is_integer(), "to_admit_high is not an integer, instead it is" + str(to_admit_high)

        to_admit_low = blind_strategy['low']*(game.categoriess["Q3"].get_size() + game.categories["Q4"].get_size())
        assert to_admit_low.is_integer(), "to_admit_low is not an integer, instead it is" + str(to_admit_low)
        '''
        # if we've passed the asserts then we can figure out how to distribute amongst the strategies if we can't get a perfect split based on the ratio between high and low
        # we multiply the category size by the blind strategy and we round off to the nearest integer, then divide down again
        self.strategy["Q1"] = np.round(blind_strategy["high"]*game.categories["Q1"].get_size(), 0)/game.categories["Q1"].get_size()
        self.strategy["Q2"] = np.round(blind_strategy["high"]*game.categories["Q2"].get_size(), 0)/game.categories["Q2"].get_size()
        self.strategy["Q3"] = np.round(blind_strategy["low"]*game.categories["Q3"].get_size(), 0)/game.categories["Q3"].get_size()
        self.strategy["Q4"] = np.round(blind_strategy["low"]*game.categories["Q4"].get_size(), 0)/game.categories["Q4"].get_size()


    def calculate_win_chance(self, players):
        win_percent = self.win_value / (sum([player.get_win_value() for player in players]))
        return win_percent

    def calc_expected_attendees(self, strategy, game):
        '''
        This method calculates the expected attendees from a particular strategy in context of all other player's strategies
        '''
        other_players = [player for player in game.players if player != self]
        #print(other_players)
        achieved_result_pct = {}
        for category in game.categories.values():
            # the meat
            achieved_result_pct[category.get_name()] = strategy[category.get_name()] * (1 - self.calculate_percentage_lost_to_others(other_players, category.get_name()))
        return achieved_result_pct


    def calculate_percentage_lost_to_others(self, other_players, category):
        '''
        This method returns the percentage of a category lost to others regardless of our own strategic occupation.
        Parameters:
        1. other_players: a list of all other players in the game
        2. category: the category we're looking at
        '''
        def helper(occupancy_list, index):

            _occ = occupancy_list
            #print(_occ)
            # start adding up the probabilities of the event
            prob_event = 1
            # include things in the denominator
            denom = self.win_value

            # check if we're at the bottom
            if index == len(_occ)-1:
                # calculate the value of this event
                for i in range(len(_occ)):
                    occupies = _occ[i]
                    if occupies:
                        prob_event *= other_players[i].strategy[category]
                        denom += other_players[i].win_value
                    else:
                        prob_event *= (1-other_players[i].strategy[category])
                # actual value calculation for a loss
                return prob_event * (1 - self.win_value/denom)

            else:
                _index = index + 1
                false_val = helper(occupancy_list=_occ, index=_index)
                _occ[_index] = True
                true_val = helper(occupancy_list=_occ, index=_index)
                return false_val + true_val

        f_start = [False for i in range(len(other_players))]
        #print(f_start)
        f_val = helper(f_start, 0)
        #print(f_val)
        f_start[0] = True
        t_val = helper(f_start, 0)

        return f_val + t_val

    def eval_optimal_top_k(self,strategy_numbers:dict[str:int],categories:dict[str:Category], k:int, log_normal=False)->float:
        '''
        This method finds the expected value of a particular distribution of top k over a strategy
        Inputs:
        strategy_numbers: a dictionary describing the number of attending students
        categories: a dictionary of the categories themselves
        k: the top k number
        Returns:
        total_value: the expected value of the top k students under this strategy
        '''
        # store the k value for each category name, initialize at 0
        k_vals = {category.get_name():0 for category in categories.values()}
        # store the total alue
        total_value = 0

        max_category = "" # store the name of the maximum category

        # loop up to k
        for i in range(k):
            max_val = float('-inf') # initialize maximum value
            for category in categories.values(): # for each category, we look up the z_score of
                # for each category we look up the z-score of a number of samples and the top k
                z_score = df_lookup(num_samples=strategy_numbers[category.get_name()], top_k=min(k_vals[category.get_name()]+1, strategy_numbers[category.get_name()])) # we're looking this up like this because we need to ensure k doesn't exceed the amount in the category size

                if not log_normal:
                    value = category.mean + z_score * category.std
                else:
                    value = np.exp(category.mean + z_score * category.std)
                if value > max_val:
                    max_val = value
                    max_category = category.get_name()

            total_value += max_val
            k_vals[max_category] += 1

        return total_value

    def greedy_top_k_br(self, game, feasible_strategy_numbers:dict[str:float], k:int, blind=False):
        to_admit = game.to_admit
        # strategy of actual admittees
        new_strategy = {category.get_name():0 for category in game.categories.values()}
        if not blind:
            for i in range(to_admit):
                max_val = float('-inf')
                max_cat = ""
                for category in game.categories.values():
                    if 1 + new_strategy[category.get_name()] <= feasible_strategy_numbers[category.get_name()]:
                        name = category.get_name()
                        temp_strat = new_strategy.copy()
                        temp_strat[name] += 1
                        _val_strat = self.eval_optimal_top_k(strategy_numbers=temp_strat, categories=game.categories, k=k, log_normal=game.log_normal)
                        if _val_strat > max_val:
                            max_val = _val_strat
                            max_cat = name

                new_strategy[max_cat] += 1

            self.strategy = {category.get_name():new_strategy[category.get_name()]/feasible_strategy_numbers[category.get_name()] for category in game.categories.values()}

            #print("line 171 update", self.strategy)
            self.update_blind_strategy(strategy=self.strategy, game=game)

        else:
            # the blind agent just takes the high mean players
            high_nums = feasible_strategy_numbers["Q1"] + feasible_strategy_numbers["Q2"]
            low_nums = feasible_strategy_numbers["Q3"] + feasible_strategy_numbers["Q4"]

            high_admit = min(to_admit, high_nums)
            remainder = to_admit-high_admit

            blind_strategy = {"high":high_admit/high_nums, "low":remainder/low_nums}
            self.update_strategy(blind_strategy=blind_strategy, game=game)





    def best_response(self, game):
        assert type(game) == Game
        '''
        This method calculates the best response in response to a game class and updates the strategy based on the best response type
        '''
        max_admit = game.to_admit
        admits = 0

        # calculate the maximum number of students we can get
        max_strat = {}
        for category in game.categories.values():
            max_strat[category.get_name()] = 1
        feasible_strat = self.calc_expected_attendees(strategy=max_strat, game=game)


        feasible_strategy_numbers = {}
        for category in game.categories.values():
            feasible_strategy_numbers[category.get_name()] = feasible_strat[category.get_name()]*category.get_size()


        if game.game_mode_type == "expected":
            # use the expected case algorithm to evaluate what the expected best response would be in this setting

            # what are we trying to maximize in this setting?
            # c(game) = sum(attendees) - (num_attendees-desired_attendees)^2
            # first term wants you to maximize the number of students you admit, the second term caps it

            # in order to maximize this, we look at other players' allocation or occupancy in each category
            # and calculate how many admissions to give out in order of best to worst


            if not self.blind:
                new_strat = {category.get_name():0 for category in game.categories.values()}
                # follow the simple logic of increasing admittances to Q1 > Q2 > Q3 > Q4 etc
                for cat_name in ["Q1", "Q2", "Q3", "Q4"]:
                    if feasible_strategy_numbers[cat_name] <= max_admit:
                        # maxing out the category, so we just admit everyone
                        max_admit -= feasible_strategy_numbers[cat_name]
                        new_strat[cat_name] = 1
                    else:
                        # we can't max out the category, so we admit as many as desired and then stop
                        unrounded_strat = max_admit/feasible_strategy_numbers[cat_name]
                        # we need to modify this here to make it an integer (so long as its feasible)
                        new_strat[cat_name] = np.ceil(unrounded_strat * game.categories[cat_name].get_size())/game.categories[cat_name].get_size()
                        break

                # convert new strat numbers to percentages and then project

                self.strategy = new_strat
                self.update_blind_strategy(strategy=self.strategy, game=game)


            elif self.blind:
                # if our player is blind then we just have Q1 + Q2 > Q3 + Q4

                # so we add together category Q1 and Q2 as well as Q3 and Q4
                high_numbers = feasible_strategy_numbers["Q1"] + feasible_strategy_numbers["Q2"]
                low_numbers = feasible_strategy_numbers["Q3"] + feasible_strategy_numbers["Q4"]
                new_strat = {}

                # we want to admit in high, h
                high_admit = min(high_numbers, max_admit)
                low_admit = min(low_numbers, max_admit-high_admit)

                real_strat_high = high_admit/high_numbers
                real_strat_low = low_admit/low_numbers

                self.blind_strategy['high'] = real_strat_high
                self.blind_strategy['low'] = real_strat_low
                self.update_strategy(blind_strategy=self.blind_strategy, game=game)


        elif game.game_mode_type == "top_k":
            # use the top k algorithm to evaluate what the expected best response would be
            # c(game) = sum(top_k) - (num_attendees-desired_attendees)^2
            # first term wants you to maximize the number of students you admit, the second term caps it

            # in order to maximize this we keep building up students by student until the marginal value gained from having additional students is less than the chance of finding someone better
            # this is a greedy method

            # the perfect method is to literally find
            '''
            greedy top_k best response process
            '''
            self.greedy_top_k_br(game=game, feasible_strategy_numbers=feasible_strategy_numbers, k=game.top_k, blind=self.blind)

class Game():
    '''
    Game class meant for creating specific instances of games, both to find equilibrium points and also to simulate those games
    '''
    def __init__(self, num_players:int, to_admit: int, players:list[Player], categories:dict[str:Category], game_mode_type:str, top_k=None, log_normal=False):
        '''
        Initializes a game object based on:

            num_players->int : the number of players in a game
            to_admit->int : the number of students each player is admitting
            win_vals->list[float] : the associated "win value" with each player
            categories->list[Category] : a list of the categories of the students
            game_mode_type->str : the type of the game, either "top_k" or "expected"
        '''

        self.num_players = num_players
        self.players = players
        self.player_dict = {player.name:player for player in self.players}
        self.to_admit = to_admit
        self.categories = categories
        self.category_keys = ["Q1", "Q2", "Q3", "Q4"]
        self.blind_categories = self.generate_blind_cat()
        self.game_mode_type = game_mode_type
        self.top_k = top_k
        self.log_normal = log_normal

    def generate_blind_cat(self):
        high = CombinedCategory(
            name="high", mean1=self.categories["Q1"].get_mean(), mean2=self.categories["Q2"].get_mean(),
            std1=self.categories["Q1"].get_std(), std2=self.categories["Q2"].get_std(),
            size1=self.categories["Q1"].get_size(), size2=self.categories["Q2"].get_size()
        )
        low = CombinedCategory(
            name="low", mean1=self.categories["Q3"].get_mean(), mean2=self.categories["Q4"].get_mean(),
            std1=self.categories["Q3"].get_std(), std2=self.categories["Q4"].get_std(),
            size1=self.categories["Q3"].get_size(), size2=self.categories["Q4"].get_size()
        )
        return {"high":high, "low":low}


    def find_strategies_iterated_br(self):
        '''
        This method finds the stable strategies for each player based on iterated best response. If a stable profile is found it is a Nash Equilibrium

        The method works by iterating through the list of players and asking each off them to best respond to the game object as it stands.
        If after one iteration of going through all players, no players' strategies change, we have found a stable point and exit. The loop.

        Has no inputs. But the resultant strategies are updated in the strategy dictionaries of the players contained in the list.
        '''
        last_strats = None

        # while last strats aren't the same as the current updated list, loop (detects if there's no change from looping)

        # NOTE: straight equality (==) CAN be used here, because python does an element-wise equality check of lists, which then does an equality check on the nested dictionaries, very cool!
        looped = 0
        while last_strats != self.get_strat_list():
            # update last strats to the current strats before updating our strategies in the inner loop
            last_strats = self.get_strat_list()
            for player in self.players:
                if player.level >= looped:
                    player.best_response(self)
                print(player.name, player.strategy)
            looped += 1
            print()
        #print("Woohoo! Converged!")
        #print()

    def get_strat_list(self):
        '''
        This method loops through the player list and gets a list of their respective strategies
        '''
        return [player.strategy for player in self.players]